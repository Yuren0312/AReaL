# SPDX-License-Identifier: Apache-2.0
"""Round-level RollPacker scheduler: speculative prompts + deferred re-entry."""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from areal.infra.rollpacker.stream import PromptStream

SubmitFn = Callable[[dict[str, Any]], int]
WaitFn = Callable[[int, float], Any]
CancelFn = Callable[[int], bool]


@dataclass
class PackedRoundResult:
    """Telemetry and payload of one packed rollout round."""

    batch: list[Any] = field(default_factory=list)
    prompts: list[dict[str, Any]] = field(default_factory=list)
    task_ids: list[int] = field(default_factory=list)
    cancelled: int = 0
    failed: int = 0
    deferred: int = 0
    quiesced: bool = True
    cleanup_remote_s: float = 0.0
    prompt_wait_s: float = 0.0


class PackedRoundScheduler:
    """Drive rollout rounds over a submit / wait / cancel engine interface.

    * ``submit(prompt) -> task_id`` enqueues one prompt.
    * ``wait(task_id, timeout)`` returns the trajectory, ``None`` for a
      rejected rollout, and raises ``TimeoutError`` when not ready.
    * ``cancel(task_id)`` requests best-effort cancellation.

    Each round submits ``batch_size + extra_prompts`` prompts concurrently.
    The first ``batch_size`` prompts returning a non-``None`` trajectory are
    accepted. Everything else is cancelled through the cancellation fence and
    its prompt is returned to the front of the stream for the next round
    (in original admission order). Rejected (``None``) prompts do not consume
    an accepted slot; a replacement prompt is pulled from the stream to keep
    the round full.
    """

    def __init__(
        self,
        stream: PromptStream,
        *,
        submit: SubmitFn,
        wait: WaitFn,
        cancel: CancelFn,
        batch_size: int,
        extra_prompts: int = 0,
        poll_interval: float = 0.05,
        quiesce_timeout: float = 2.0,
        wait_timeout: float | None = None,
        time_fn: Callable[[], float] = time.perf_counter,
    ):
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if extra_prompts < 0:
            raise ValueError(f"extra_prompts must be >= 0, got {extra_prompts}")
        self.stream = stream
        self.submit = submit
        self.wait = wait
        self.cancel = cancel
        self.batch_size = int(batch_size)
        self.extra_prompts = int(extra_prompts)
        self.poll_interval = float(poll_interval)
        self.quiesce_timeout = float(quiesce_timeout)
        self.wait_timeout = wait_timeout
        self._time = time_fn

    def _wait_ready(self, task_id: int, timeout: float) -> tuple[bool, Any]:
        try:
            return True, self.wait(task_id, timeout)
        except TimeoutError:
            return False, None

    def run_round(self) -> PackedRoundResult:
        started = self._time()
        target = self.batch_size
        round_prompts = self.stream.take(target + self.extra_prompts)
        if not round_prompts:
            raise RuntimeError("RollPacker: prompt stream is exhausted")

        result = PackedRoundResult()
        pending: dict[int, dict[str, Any]] = {}
        order: list[int] = []

        def admit(prompt: dict[str, Any]) -> None:
            task_id = self.submit(prompt)
            pending[task_id] = prompt
            order.append(task_id)

        for prompt in round_prompts:
            admit(prompt)

        deadline = (
            None if self.wait_timeout is None else started + self.wait_timeout
        )

        while pending and len(result.batch) < target:
            for task_id in list(pending.keys()):
                if len(result.batch) >= target:
                    break
                wait_for = self.poll_interval
                if deadline is not None:
                    remaining = deadline - self._time()
                    if remaining <= 0:
                        raise TimeoutError(
                            "RollPacker round exceeded wait_timeout="
                            f"{self.wait_timeout}s with "
                            f"{len(result.batch)}/{target} groups ready"
                        )
                    wait_for = min(wait_for, remaining)
                ready, traj = self._wait_ready(task_id, wait_for)
                if not ready:
                    continue
                prompt = pending.pop(task_id)
                if traj is None:
                    result.failed += 1
                    # Keep the round full when possible.
                    if len(result.batch) + len(pending) < target:
                        replacements = self.stream.take(1)
                        for repl in replacements:
                            admit(repl)
                else:
                    result.batch.append(traj)
                    result.prompts.append(prompt)
                    result.task_ids.append(task_id)

        if len(result.batch) < target:
            unfinished = [tid for tid in order if tid in pending]
            for tid in unfinished:
                self.cancel(tid)
            self._quiesce(unfinished)
            lost_prompts = [pending[tid] for tid in unfinished]
            if lost_prompts:
                self.stream.return_to_front(lost_prompts)
                result.deferred = len(lost_prompts)
            result.cleanup_remote_s = self._time() - started
            raise RuntimeError(
                "RollPacker round produced only "
                f"{len(result.batch)}/{target} trainable groups"
            )

        loser_ids = [tid for tid in order if tid in pending]
        loser_prompts = [pending[tid] for tid in loser_ids]
        for tid in loser_ids:
            self.cancel(tid)
        quiesced, cleanup_s = self._quiesce(loser_ids)
        result.cancelled = len(loser_ids)
        result.quiesced = quiesced
        result.cleanup_remote_s = cleanup_s
        if loser_prompts:
            self.stream.return_to_front(loser_prompts)
            result.deferred = len(loser_prompts)
        result.prompt_wait_s = self._time() - started
        return result

    def _quiesce(self, task_ids: list[int]) -> tuple[bool, float]:
        """Wait (bounded) until cancelled tasks have settled."""
        if not task_ids:
            return True, 0.0
        started = self._time()
        still = set(task_ids)
        while still:
            for tid in list(still):
                ready, _ = self._wait_ready(tid, min(self.poll_interval, 0.01))
                if ready:
                    still.discard(tid)
            if not still:
                break
            if self._time() - started >= self.quiesce_timeout:
                return False, self._time() - started
        return True, self._time() - started


def sample_packed_round(
    stream: PromptStream,
    *,
    submit: SubmitFn,
    wait: WaitFn,
    cancel: CancelFn,
    batch_size: int,
    extra_prompts: int = 0,
    extra_samples: int = 0,
    poll_interval: float = 0.05,
    quiesce_timeout: float = 2.0,
    wait_timeout: float | None = None,
) -> PackedRoundResult:
    """One-shot helper: run a single packed round on an engine adapter.

    ``extra_samples`` is accepted for API symmetry with ``RollPackerConfig``;
    the intra-prompt race is performed inside the packed workflow
    (``PackedRLVRWorkflow`` / ``PackedAgenticWorkflow``).
    """
    if extra_samples < 0:
        raise ValueError(f"extra_samples must be >= 0, got {extra_samples}")
    scheduler = PackedRoundScheduler(
        stream,
        submit=submit,
        wait=wait,
        cancel=cancel,
        batch_size=batch_size,
        extra_prompts=extra_prompts,
        poll_interval=poll_interval,
        quiesce_timeout=quiesce_timeout,
        wait_timeout=wait_timeout,
    )
    return scheduler.run_round()