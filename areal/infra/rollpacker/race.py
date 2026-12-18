# SPDX-License-Identifier: Apache-2.0
"""Intra-prompt candidate race with a bounded cancellation fence."""

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

T = TypeVar("T")
CandidateFactory = Callable[[int], Awaitable[Any]]


@dataclass
class PackedRaceResult(Generic[T]):
    """Outcome of one intra-prompt race."""

    winners: list[tuple[int, Any]] = field(default_factory=list)
    cancelled: int = 0
    quiesced: bool = True
    cleanup_remote_s: float = 0.0
    invalid: int = 0
    errors: list[tuple[int, BaseException]] = field(default_factory=list)


class SessionFence:
    """Cancel loser tasks and wait (bounded) until they have unwound.

    The fence guarantees the round never blocks forever on a slow loser:
    after ``quiesce_timeout`` seconds the remaining tasks are left to the
    event loop and ``quiesced=False`` is reported (to be counted as a metric).
    """

    def __init__(self, quiesce_timeout: float = 2.0):
        if quiesce_timeout < 0:
            raise ValueError(
                f"quiesce_timeout must be >= 0, got {quiesce_timeout}"
            )
        self.quiesce_timeout = float(quiesce_timeout)

    async def cancel_and_quiesce(
        self, pending: list[asyncio.Task[Any]]
    ) -> tuple[int, bool, float]:
        """Cancel ``pending`` tasks and wait up to ``quiesce_timeout`` seconds.

        Returns ``(num_cancelled, quiesced, elapsed_seconds)``.
        """
        if not pending:
            return 0, True, 0.0
        started = time.perf_counter()
        for task in pending:
            if not task.done():
                task.cancel()
        done, not_done = await asyncio.wait(pending, timeout=self.quiesce_timeout)
        for task in done:
            if task.cancelled():
                continue
            # Losers may fail while unwinding; retrieve the exception so the
            # event loop does not warn about an unretrieved exception.
            _ = task.exception()
        quiesced = not not_done
        elapsed = time.perf_counter() - started
        return len(pending), quiesced, elapsed


class PackedGroupRunner:
    """Run ``group_size + extra_samples`` candidates and keep the first valid G.

    ``factory(idx)`` returns an awaitable candidate result for candidate
    ``idx``. Candidates are accepted strictly in completion order (ties broken
    by ``idx``); once ``group_size`` valid candidates are collected, every
    remaining candidate is cancelled through :class:`SessionFence`.
    """

    def __init__(
        self,
        group_size: int,
        extra_samples: int = 0,
        *,
        validator: Callable[[Any], bool] | None = None,
        quiesce_timeout: float = 2.0,
    ):
        if group_size <= 0:
            raise ValueError(f"group_size must be positive, got {group_size}")
        if extra_samples < 0:
            raise ValueError(f"extra_samples must be >= 0, got {extra_samples}")
        self.group_size = int(group_size)
        self.extra_samples = int(extra_samples)
        self.validator = validator
        self.fence = SessionFence(quiesce_timeout)

    async def run(self, factory: CandidateFactory) -> PackedRaceResult:
        total = self.group_size + self.extra_samples
        idx_of: dict[asyncio.Task[Any], int] = {}
        for idx in range(total):
            task = asyncio.create_task(factory(idx))
            idx_of[task] = idx

        pending: set[asyncio.Task[Any]] = set(idx_of)
        result: PackedRaceResult = PackedRaceResult()
        winner_tasks: set[asyncio.Task[Any]] = set()
        inspected: set[asyncio.Task[Any]] = set()

        try:
            while pending and len(result.winners) < self.group_size:
                done, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                for task in sorted(done, key=lambda t: idx_of[t]):
                    inspected.add(task)
                    idx = idx_of[task]
                    if task.cancelled():
                        result.cancelled += 1
                        continue
                    exc = task.exception()
                    if exc is not None:
                        result.errors.append((idx, exc))
                        continue
                    cand = task.result()
                    if self.validator is not None and not self.validator(cand):
                        result.invalid += 1
                        continue
                    result.winners.append((idx, cand))
                    winner_tasks.add(task)
                    if len(result.winners) >= self.group_size:
                        break

            # Drain bookkeeping for tasks that completed in the same tick but
            # were not needed, and collect the tasks that are still running.
            losers = [
                task
                for task in idx_of
                if task not in winner_tasks and not task.done()
            ]
            for task in idx_of:
                if task in inspected or task in winner_tasks or not task.done():
                    continue
                inspected.add(task)
                if task.cancelled():
                    result.cancelled += 1
                else:
                    exc = task.exception()
                    if exc is not None:
                        result.errors.append((idx_of[task], exc))

            cancelled, quiesced, elapsed = await self.fence.cancel_and_quiesce(
                losers
            )
            result.cancelled += cancelled
            if result.cancelled > 0:
                result.quiesced = quiesced
                result.cleanup_remote_s = elapsed
            return result
        except BaseException:
            # Parent cancelled (or unexpected error): fence children first.
            await self.fence.cancel_and_quiesce(
                [task for task in idx_of if not task.done()]
            )
            raise