# SPDX-License-Identifier: Apache-2.0

import uuid
from collections.abc import Callable
from typing import Any

import torch
from transformers import PreTrainedTokenizerFast

from areal import workflow_context
from areal.api import AsyncRewardWrapper, InferenceEngine, ModelRequest, RolloutWorkflow
from areal.api.cli_args import GenerationHyperparameters
from areal.utils import logging, stats_tracker
from areal.utils.hf_utils import apply_chat_template

logger = logging.getLogger("MultiTurnWorkflow")


class MultiTurnWorkflow(RolloutWorkflow):
    """Multi-attempt workflow that retries generation until the reward is positive."""

    def __init__(
        self,
        reward_fn: Callable[..., Any],
        gconfig: GenerationHyperparameters,
        tokenizer: PreTrainedTokenizerFast,
        max_turns: int,
        turn_discount: float,
    ):
        if max_turns <= 0:
            raise ValueError("max_turns must be positive")
        if not (0.0 < turn_discount <= 1.0):
            raise ValueError("turn_discount must be in (0, 1].")

        self.reward_fn = reward_fn
        self.gconfig = gconfig.new_with_stop_and_pad_token_ids(tokenizer)
        self.tokenizer = tokenizer
        self.max_turns = max_turns
        self.turn_discount = turn_discount
        self.async_reward_fn = AsyncRewardWrapper(reward_fn)

        # Create tokens that should be amended if the answer is incorrect.
        # This method eliminates the encode-decode inconsistency issue and cancels system prompts.
        messages = [{"role": "assistant", "content": "some random message."}]
        s1 = apply_chat_template(self.tokenizer, messages, tokenize=True)
        messages += [
            {
                "role": "user",
                "content": "Your answer is either wrong or not parsable to the reward function. You may misunderstand the original question. "
                "Please carefully read the original question, check the previous errors, and try to answer it again.",
            }
        ]
        s2 = apply_chat_template(
            self.tokenizer, messages, tokenize=True, add_generation_prompt=True
        )
        self.multi_turn_prompt_ids = s2[len(s1) :]

    async def arun_episode(self, engine: InferenceEngine, data: dict[str, Any]):
        return await self._run_single(engine, data)

    async def _run_single(
        self, engine: InferenceEngine, data: dict[str, Any]
    ) -> dict[str, torch.Tensor]:
        # Enforces `n_samples=1`
        # Placeholders for the results
        seq, logprobs, loss_mask, versions, turn_ids = [], [], [], [], []
        messages = data["messages"]
        # Convert the prompt into input_ids
        input_ids: list[int] = apply_chat_template(
            self.tokenizer,
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        # Run multi-turn rollout until correct
        t = 0
        reward = 0.0
        discount = 1.0
        prompt_str = ""
        completions_str = ""
        is_truncated = False
        while reward == 0.0 and t < self.max_turns:
            # Send generate request to get the response.
            req = ModelRequest(
                rid=uuid.uuid4().hex,
                input_ids=input_ids,
                gconfig=self.gconfig.new(n_samples=1),
                tokenizer=self.tokenizer,
            )
            resp = await engine.agenerate(req)
            # Only the final turn determines whether the trajectory itself was
            # truncated; a later turn supersedes an earlier length stop.
            is_truncated = resp.stop_reason == "length"
            # compute reward: 1 for correct and 0 otherwise
            prompt_str = self.tokenizer.decode(input_ids)
            completions_str = self.tokenizer.decode(resp.output_tokens)
            reward = await self.async_reward_fn(
                prompt_str,
                completions_str,
                resp.input_tokens,
                resp.output_tokens,
                **data,
            )
            # Amend results
            input_len = len(resp.input_tokens) - len(seq)
            assert len(seq) == 0 or resp.input_tokens[:-input_len] == seq, (
                seq,
                resp.input_tokens[:-input_len],
                len(seq),
                len(resp.input_tokens[:-input_len]),
            )
            seq += resp.input_tokens[-input_len:] + resp.output_tokens
            logprobs += [0.0] * input_len + resp.output_logprobs
            loss_mask += [0] * input_len + [1] * resp.output_len
            versions += [-1] * input_len + resp.output_versions
            turn_ids += [-1] * input_len + [t] * resp.output_len
            # Increase counter
            t += 1
            # Amend a prompt if the previous answer is incorrect
            if reward == 0.0 and t < self.max_turns:
                input_ids = input_ids + resp.output_tokens
                if (
                    resp.output_tokens
                    and resp.output_tokens[-1] != self.tokenizer.eos_token_id
                ):
                    input_ids += [self.tokenizer.eos_token_id]
                input_ids += self.multi_turn_prompt_ids
                discount *= self.turn_discount

        reward = float(reward * discount)

        # Log reward.
        stats_tracker.get(workflow_context.stat_scope()).scalar(
            reward=reward, num_turns=t
        )

        res = dict(
            input_ids=torch.tensor(seq, dtype=torch.int32),
            logprobs=torch.tensor(logprobs, dtype=torch.float32),
            loss_mask=torch.tensor(loss_mask, dtype=torch.int32),
            versions=torch.tensor(versions, dtype=torch.int32),
            turn_ids=torch.tensor(turn_ids, dtype=torch.int32),
            rewards=torch.tensor(reward, dtype=torch.float32),
            attention_mask=torch.ones(len(seq), dtype=torch.bool),
            is_truncated=torch.tensor(is_truncated, dtype=torch.bool),
        )
        return {k: v.unsqueeze(0) for k, v in res.items()}
class PackedAgenticWorkflow(MultiTurnWorkflow):
    """Multi-turn (agentic) workflow with intra-prompt RollPacker racing.

    Each candidate runs the full multi-turn episode (up to ``max_turns``
    turns). The first ``group_size`` candidates with a finite reward are kept;
    the losers are cancelled through :class:`SessionFence`.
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

    async def arun_episode(self, engine: InferenceEngine, data: dict[str, Any]):
        import math

        from areal.infra.rollpacker.race import PackedGroupRunner
        from areal.utils.data import (
            RolloutGroup,
            concat_padded_tensors,
            get_batch_size,
        )

        async def run_candidate(idx: int) -> dict[str, Any]:
            result = await self._run_single(engine, data)
            reward = float(result["rewards"].item())
            return {
                "result": result,
                "reward": reward,
                "valid": math.isfinite(reward),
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
                f"PackedAgenticWorkflow: only {len(race.winners)}/"
                f"{self.group_size} valid candidates "
                f"(invalid={race.invalid}, errors={len(race.errors)})"
            )
        winners = [
            cand for _, cand in sorted(race.winners, key=lambda item: item[0])
        ]
        items = [w["result"] for w in winners]
        merged = concat_padded_tensors(items)
        merged["rollout_group"] = RolloutGroup(
            tuple(get_batch_size(item) for item in items),
            tuple(float(w["reward"]) for w in winners),
        )
        return merged
