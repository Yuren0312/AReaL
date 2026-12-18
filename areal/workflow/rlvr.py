# SPDX-License-Identifier: Apache-2.0

import math
import uuid
from collections.abc import Callable
from typing import Any

import torch
from transformers import PreTrainedTokenizerFast

from areal import workflow_context
from areal.api import (
    AsyncRewardWrapper,
    InferenceEngine,
    ModelRequest,
    ModelResponse,
    RolloutWorkflow,
)
from areal.api.cli_args import GenerationHyperparameters
from areal.engine.r3.preprocess import preprocess_routed_experts_batch
from areal.utils import logging, stats_tracker
from areal.utils.dynamic_import import import_from_string
from areal.utils.hf_utils import apply_chat_template
from areal.utils.perf_tracer import (
    atrace_session_phase,
    session_context,
    trace_session,
)

logger = logging.getLogger("RLVRWorkflow")


def default_get_input_ids_fn(
    data: Any,
    tokenizer: PreTrainedTokenizerFast,
    enable_thinking: bool,
) -> list[int]:
    return apply_chat_template(
        tokenizer,
        data,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def default_data_extract_prompt_fn(data: dict[str, Any]) -> Any:
    return data["messages"]


class RLVRWorkflow(RolloutWorkflow):
    """Single-turn reward learning workflow supporting optional thinking tokens."""

    def __init__(
        self,
        reward_fn: Callable[..., Any] | str,
        gconfig: GenerationHyperparameters,
        tokenizer: PreTrainedTokenizerFast | str,
        enable_thinking: bool = False,
        get_input_ids_fn: Callable[[Any, PreTrainedTokenizerFast, bool], list[int]]
        | str = default_get_input_ids_fn,
        data_extract_prompt_fn: Callable[[dict[str, Any]], Any]
        | str = default_data_extract_prompt_fn,
        r3_num_moe_layers: int | None = None,
        r3_topk: int | None = None,
    ):
        self.reward_fn = reward_fn
        self.tokenizer = tokenizer
        if isinstance(self.tokenizer, str):
            from areal.utils.hf_utils import load_hf_tokenizer

            tokenizer = load_hf_tokenizer(self.tokenizer)
            self.tokenizer = tokenizer
        self.gconfig = gconfig.new_with_stop_and_pad_token_ids(self.tokenizer)
        self.enable_thinking = enable_thinking
        if not isinstance(reward_fn, str):
            self.async_reward_fn = AsyncRewardWrapper(reward_fn)
        # Support string paths for get_input_ids_fn
        if isinstance(get_input_ids_fn, str):
            get_input_ids_fn = import_from_string(get_input_ids_fn)
        self.get_input_ids_fn = get_input_ids_fn
        # Support string paths for data_extract_prompt_fn
        if isinstance(data_extract_prompt_fn, str):
            data_extract_prompt_fn = import_from_string(data_extract_prompt_fn)
        self.data_extract_prompt_fn = data_extract_prompt_fn
        self.r3_num_moe_layers = r3_num_moe_layers
        self.r3_topk = r3_topk

    @trace_session("reward")
    async def _compute_rewards(
        self,
        resp: ModelResponse,
        prompt_str: str,
        task_data: dict[str, Any],
    ) -> float:
        """Decode completion and compute reward.

        Traces reward phase execution for SessionTracer. Decodes output tokens
        to string, calls async reward function, and logs metric to stats tracker.

        Returns
        -------
        float
            Reward value.
        """
        completions_str = self.tokenizer.decode(resp.output_tokens)
        reward = await self.async_reward_fn(
            prompt_str,
            completions_str,
            resp.input_tokens,
            resp.output_tokens,
            **task_data,
        )

        return reward

    @session_context()
    async def _collect_samples(
        self,
        engine: InferenceEngine,
        req: ModelRequest,
        prompt_str: str,
        task_data: dict[str, Any],
    ) -> tuple[ModelResponse, float]:
        """Generate one sample and compute its reward.

        Registers a new session for this sample, calls engine.agenerate,
        computes reward, and logs metrics. SessionTracer automatically
        tracks generate and reward phases via @trace_session decorators.

        Returns
        -------
        tuple[ModelResponse, float]
            Model response and reward value.
        """
        async with atrace_session_phase("generate"):
            resp = await engine.agenerate(req)

        reward = await self._compute_rewards(resp, prompt_str, task_data)

        stats_tracker.get(workflow_context.stat_scope()).scalar(reward=reward)

        return resp, reward

    async def arun_episode(
        self, engine: InferenceEngine, data: dict[str, Any]
    ) -> dict[str, torch.Tensor]:
        # NOTE: load reward function dynamically if given as string
        if isinstance(self.reward_fn, str):
            self.reward_fn = import_from_string(self.reward_fn)
            self.async_reward_fn = AsyncRewardWrapper(self.reward_fn)

        input_ids = self.get_input_ids_fn(
            self.data_extract_prompt_fn(data),
            self.tokenizer,
            self.enable_thinking,
        )
        req = ModelRequest(
            rid=uuid.uuid4().hex,
            input_ids=input_ids,
            gconfig=self.gconfig.new(n_samples=1),
            tokenizer=self.tokenizer,
        )

        prompt_str = self.tokenizer.decode(input_ids)

        # Generate single response and compute reward
        resp, reward = await self._collect_samples(engine, req, prompt_str, data)

        # Build result tensor dict with batch dim 1
        seq = resp.input_tokens + resp.output_tokens
        logprobs = [0.0] * resp.input_len + resp.output_logprobs
        loss_mask = [0] * resp.input_len + [1] * resp.output_len
        versions = [-1] * resp.input_len + resp.output_versions
        turn_ids = [-1] * resp.input_len + [0] * resp.output_len

        res = {
            "input_ids": torch.tensor(seq, dtype=torch.int32),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.int32),
            "logprobs": torch.tensor(logprobs, dtype=torch.float32),
            "versions": torch.tensor(versions, dtype=torch.int32),
            "turn_ids": torch.tensor(turn_ids, dtype=torch.int32),
            "attention_mask": torch.ones(len(seq), dtype=torch.bool),
            "rewards": torch.tensor(reward, dtype=torch.float32),
            "is_truncated": torch.tensor(
                resp.stop_reason == "length", dtype=torch.bool
            ),
        }
        if self.gconfig.score_centering_top_k:
            from areal.utils.score_centering import trajectory_heads

            res.update(trajectory_heads(resp, self.gconfig.score_centering_top_k))
        batched = {k: v.unsqueeze(0) for k, v in res.items()}
        if resp.routed_experts is not None:
            if self.r3_num_moe_layers is None or self.r3_topk is None:
                raise ValueError(
                    "RLVRWorkflow received routed_experts but R3 MoE shape is not "
                    "configured. Pass r3_num_moe_layers and r3_topk."
                )
            batched.update(
                preprocess_routed_experts_batch(
                    [resp.routed_experts],
                    seq_lens=[len(seq)],
                    num_moe_layers=self.r3_num_moe_layers,
                    topk=self.r3_topk,
                )
            )
        return batched
class PackedRLVRWorkflow(RLVRWorkflow):
    """RLVR workflow with intra-prompt RollPacker racing.

    Runs ``group_size + extra_samples`` single-sample candidates concurrently
    for one prompt, keeps the first ``group_size`` candidates with a finite
    reward and a policy version consistent with the engine, cancels the losers
    through :class:`SessionFence`, and returns a concatenated tensor dict with
    batch dimension ``group_size`` plus a ``rollout_group`` carrying the
    per-trajectory rewards.
    """

    def __init__(
        self,
        *args: Any,
        group_size: int = 1,
        extra_samples: int = 0,
        quiesce_timeout: float = 2.0,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        if group_size <= 0:
            raise ValueError(f"group_size must be positive, got {group_size}")
        if extra_samples < 0:
            raise ValueError(f"extra_samples must be >= 0, got {extra_samples}")
        self.group_size = int(group_size)
        self.extra_samples = int(extra_samples)
        self.quiesce_timeout = float(quiesce_timeout)

    def _build_single(
        self, resp: ModelResponse, reward: float
    ) -> dict[str, torch.Tensor]:
        """Build the batch-dim-1 tensor dict for one response (mirrors
        :meth:`RLVRWorkflow.arun_episode`)."""
        seq = resp.input_tokens + resp.output_tokens
        logprobs = [0.0] * resp.input_len + resp.output_logprobs
        loss_mask = [0] * resp.input_len + [1] * resp.output_len
        versions = [-1] * resp.input_len + resp.output_versions
        turn_ids = [-1] * resp.input_len + [0] * resp.output_len

        res = {
            "input_ids": torch.tensor(seq, dtype=torch.int32),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.int32),
            "logprobs": torch.tensor(logprobs, dtype=torch.float32),
            "versions": torch.tensor(versions, dtype=torch.int32),
            "turn_ids": torch.tensor(turn_ids, dtype=torch.int32),
            "attention_mask": torch.ones(len(seq), dtype=torch.bool),
            "rewards": torch.tensor(reward, dtype=torch.float32),
            "is_truncated": torch.tensor(
                resp.stop_reason == "length", dtype=torch.bool
            ),
        }
        if self.gconfig.score_centering_top_k:
            from areal.utils.score_centering import trajectory_heads

            res.update(trajectory_heads(resp, self.gconfig.score_centering_top_k))
        batched = {k: v.unsqueeze(0) for k, v in res.items()}
        if resp.routed_experts is not None:
            if self.r3_num_moe_layers is None or self.r3_topk is None:
                raise ValueError(
                    "PackedRLVRWorkflow received routed_experts but R3 MoE shape is "
                    "not configured. Pass r3_num_moe_layers and r3_topk."
                )
            from areal.engine.r3.preprocess import preprocess_routed_experts_batch

            batched.update(
                preprocess_routed_experts_batch(
                    [resp.routed_experts],
                    seq_lens=[len(seq)],
                    num_moe_layers=self.r3_num_moe_layers,
                    topk=self.r3_topk,
                )
            )
        return batched

    async def arun_episode(
        self, engine: InferenceEngine, data: dict[str, Any]
    ) -> dict[str, Any]:
        from areal.infra.rollpacker.race import PackedGroupRunner
        from areal.utils.data import (
            RolloutGroup,
            concat_padded_tensors,
            get_batch_size,
        )

        # NOTE: load reward function dynamically if given as string
        if isinstance(self.reward_fn, str):
            self.reward_fn = import_from_string(self.reward_fn)
            self.async_reward_fn = AsyncRewardWrapper(self.reward_fn)

        input_ids = self.get_input_ids_fn(
            self.data_extract_prompt_fn(data),
            self.tokenizer,
            self.enable_thinking,
        )
        prompt_str = self.tokenizer.decode(input_ids)
        candidate_gconfig = self.gconfig.new(n_samples=1)
        get_version = getattr(engine, "get_version", None)
        expected_version = get_version() if callable(get_version) else None

        async def run_candidate(idx: int) -> dict[str, Any]:
            req = ModelRequest(
                rid=uuid.uuid4().hex,
                input_ids=input_ids,
                gconfig=candidate_gconfig,
                tokenizer=self.tokenizer,
            )
            resp, reward = await RLVRWorkflow._collect_samples(
                self, engine, req, prompt_str, data
            )
            finite = isinstance(reward, (int, float)) and math.isfinite(
                float(reward)
            )
            version_ok = (
                expected_version is None
                or not resp.output_versions
                or max(resp.output_versions) == expected_version
            )
            return {
                "resp": resp,
                "reward": float(reward) if finite else float("nan"),
                "valid": bool(finite and version_ok),
            }

        runner = PackedGroupRunner(
            self.group_size,
            self.extra_samples,
            validator=lambda cand: bool(cand.get("valid")),
            quiesce_timeout=self.quiesce_timeout,
        )
        race = await runner.run(run_candidate)
        stats_tracker.get(workflow_context.stat_scope()).scalar(
            rollpacker_cancelled=race.cancelled,
            rollpacker_invalid=race.invalid,
            rollpacker_quiesced=float(race.quiesced),
            rollpacker_cleanup_s=race.cleanup_remote_s,
        )
        if len(race.winners) < self.group_size:
            raise RuntimeError(
                f"PackedRLVRWorkflow: only {len(race.winners)}/{self.group_size} "
                f"valid candidates (invalid={race.invalid}, errors={len(race.errors)})"
            )
        winners = [
            cand for _, cand in sorted(race.winners, key=lambda item: item[0])
        ]
        items = [self._build_single(w["resp"], w["reward"]) for w in winners]
        merged = concat_padded_tensors(items)
        merged["rollout_group"] = RolloutGroup(
            tuple(get_batch_size(item) for item in items),
            tuple(float(w["reward"]) for w in winners),
        )
        return merged
