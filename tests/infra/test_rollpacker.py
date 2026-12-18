# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the RollPacker scheduling core (pure Python, no backend)."""

import asyncio
import sys

import pytest

from areal.infra.rollpacker import (
    PackedGroupRunner,
    PackedRoundScheduler,
    PromptStream,
    ResumablePromptStream,
    RollPackerConfig,
    SessionFence,
    StatefulPromptSource,
    sample_packed_round,
)
from areal.infra.rollpacker.runner import PackedRoundResult


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
def test_config_defaults_and_validation():
    cfg = RollPackerConfig()
    assert cfg.enable is False
    assert cfg.extra_prompts == 0
    assert cfg.extra_samples == 0
    cfg = RollPackerConfig(enable=True, extra_prompts=2, extra_samples=1)
    assert (cfg.enable, cfg.extra_prompts, cfg.extra_samples) == (True, 2, 1)
    with pytest.raises(ValueError):
        RollPackerConfig(extra_prompts=-1)
    with pytest.raises(ValueError):
        RollPackerConfig(extra_samples=-1)


# ---------------------------------------------------------------------------
# stream
# ---------------------------------------------------------------------------
def test_stream_take_and_cycle():
    stream = PromptStream([{"q": i} for i in range(5)], cycle=True)
    assert stream.take(3) == [{"q": 0}, {"q": 1}, {"q": 2}]
    assert stream.take(4) == [{"q": 3}, {"q": 4}, {"q": 0}, {"q": 1}]
    assert stream.epochs == 1


def test_stream_defer_preserves_order_and_takes_priority():
    stream = PromptStream([{"q": i} for i in range(6)], cycle=False)
    first = stream.take(4)  # 0,1,2,3
    # List order is the original admission order -> becomes the stream head.
    stream.return_to_front([first[1], first[3]])
    second = stream.take(3)
    assert second == [{"q": 1}, {"q": 3}, {"q": 4}]
    assert stream.take(5) == [{"q": 5}]


class _FakeLoader:
    """Minimal StatefulDataLoader look-alike over a list of batches."""

    def __init__(self, batches):
        self.batches = batches
        self.pos = 0

    def __iter__(self):
        while self.pos < len(self.batches):
            batch = self.batches[self.pos]
            self.pos += 1
            yield batch

    def state_dict(self):
        return {"pos": self.pos}

    def load_state_dict(self, state):
        self.pos = int(state["pos"])


def test_stream_non_cycling_and_state_roundtrip():
    batches = [[{"q": 0}, {"q": 1}], [{"q": 2}]]
    stream = ResumablePromptStream(StatefulPromptSource(_FakeLoader(batches)), cycle=False)
    got = stream.take(2)
    assert got == [{"q": 0}, {"q": 1}]
    stream.return_to_front([got[1]])
    state = stream.state_dict()
    assert state["deferred"] == [{"q": 1}]
    restored = ResumablePromptStream(
        StatefulPromptSource(_FakeLoader(batches)), cycle=False
    )
    restored.load_state_dict(state)
    assert restored.take(5) == [{"q": 1}, {"q": 2}]


def test_stateful_prompt_source_flattens_batches():
    src = StatefulPromptSource([[{"q": 1}, {"q": 2}], {"q": 3}])
    assert list(src) == [{"q": 1}, {"q": 2}, {"q": 3}]


# ---------------------------------------------------------------------------
# intra-prompt race
# ---------------------------------------------------------------------------
def test_race_keeps_fastest_valid_and_cancels_losers():
    async def scenario():
        cancelled_inside = []

        async def factory(idx):
            try:
                if idx == 0:
                    await asyncio.sleep(10)
                elif idx == 1:
                    await asyncio.sleep(0.01)
                elif idx == 2:
                    await asyncio.sleep(10)
                else:
                    await asyncio.sleep(0.02)
                return {"idx": idx}
            except asyncio.CancelledError:
                cancelled_inside.append(idx)
                raise

        runner = PackedGroupRunner(
            2, 2, validator=lambda c: True, quiesce_timeout=0.5
        )
        race = await runner.run(factory)
        assert [idx for idx, _ in race.winners] == [1, 3]
        assert race.cancelled == 2
        assert race.quiesced is True
        assert sorted(cancelled_inside) == [0, 2]

    asyncio.run(scenario())


def test_race_skips_invalid_and_errors():
    async def scenario():
        async def factory(idx):
            if idx == 0:
                return {"valid": False}
            if idx == 1:
                raise RuntimeError("boom")
            return {"valid": True}

        runner = PackedGroupRunner(
            1, 2, validator=lambda c: c["valid"], quiesce_timeout=0.5
        )
        race = await runner.run(factory)
        assert [idx for idx, _ in race.winners] == [2]
        assert race.invalid == 1
        assert len(race.errors) == 1

    asyncio.run(scenario())


def test_race_reports_unquiesced_slow_loser():
    async def scenario():
        async def stubborn(idx):
            if idx == 0:
                return {"valid": True}
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                # Simulate remote cleanup that ignores cancellation.
                await asyncio.sleep(0.2)
                raise
            return {"valid": True}

        runner = PackedGroupRunner(
            1, 1, validator=lambda c: c["valid"], quiesce_timeout=0.05
        )
        race = await runner.run(stubborn)
        assert [idx for idx, _ in race.winners] == [0]
        assert race.quiesced is False
        assert race.cleanup_remote_s >= 0.05
        await asyncio.sleep(0.25)  # let the stubborn loser finish

    asyncio.run(scenario())


def test_race_partial_when_not_enough_valid():
    async def scenario():
        async def factory(idx):
            if idx == 0:
                return {"valid": True}
            return {"valid": False}

        runner = PackedGroupRunner(
            2, 1, validator=lambda c: c["valid"], quiesce_timeout=0.2
        )
        race = await runner.run(factory)
        assert len(race.winners) == 1
        assert race.invalid == 2

    asyncio.run(scenario())


def test_session_fence_empty():
    async def scenario():
        cancelled, quiesced, elapsed = await SessionFence(0.1).cancel_and_quiesce([])
        assert (cancelled, quiesced, elapsed) == (0, True, 0.0)

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# round-level scheduler
# ---------------------------------------------------------------------------
class FakeEngine:
    """Deterministic in-memory engine adapter for round scheduler tests."""

    def __init__(self, latency, results=None, ignore_cancel=False):
        self.now = 0.0
        self.next_id = 0
        self.tasks = {}
        self.cancelled = []
        self.ignore_cancel = ignore_cancel
        self.latency = latency
        self.results = results or {}

    def submit(self, prompt):
        self.next_id += 1
        tid = self.next_id
        self.tasks[tid] = {
            "prompt": prompt,
            "ready": self.now + self.latency(prompt),
            "result": self.results.get(prompt["q"], {"traj": prompt}),
            "state": "running",
        }
        return tid

    def wait(self, tid, timeout):
        task = self.tasks[tid]
        if task["state"] == "cancelled":
            return None
        if task["state"] == "done":
            return task["result"]
        self.now += timeout
        if task["state"] == "cancelled":
            return None
        if self.now >= task["ready"]:
            task["state"] = "done"
            return task["result"]
        raise TimeoutError

    def cancel(self, tid):
        task = self.tasks[tid]
        if task["state"] == "running" and not self.ignore_cancel:
            task["state"] = "cancelled"
            self.cancelled.append(tid)
            return True
        return False


def _scheduler(engine, stream, batch_size, extra_prompts, **kw):
    return PackedRoundScheduler(
        stream,
        submit=engine.submit,
        wait=engine.wait,
        cancel=engine.cancel,
        batch_size=batch_size,
        extra_prompts=extra_prompts,
        poll_interval=0.1,
        quiesce_timeout=0.3,
        time_fn=lambda: engine.now,
        **kw,
    )


def test_round_accepts_batch_and_defers_surplus_prompt():
    latency = {0: 5.0, 1: 1.0, 2: 9.0, 3: 2.0}
    engine = FakeEngine(lambda p: latency[p["q"]])
    stream = PromptStream([{"q": i} for i in range(6)], cycle=True)
    sched = _scheduler(engine, stream, batch_size=2, extra_prompts=1)

    result = sched.run_round()
    assert isinstance(result, PackedRoundResult)
    assert [t["traj"]["q"] for t in result.batch] == [1, 0]
    assert result.batch == [{"traj": {"q": 1}}, {"traj": {"q": 0}}]
    assert result.cancelled == 1
    assert result.deferred == 1
    assert result.quiesced is True
    # The cancelled prompt (q=2) is returned to the stream front.
    assert stream.take(1) == [{"q": 2}]


def test_round_rollback_order_of_multiple_extras():
    latency = {0: 1.0, 1: 2.0, 2: 8.0, 3: 9.0, 4: 1.0}
    engine = FakeEngine(lambda p: latency[p["q"]])
    stream = PromptStream([{"q": i} for i in range(5)], cycle=False)
    sched = _scheduler(engine, stream, batch_size=2, extra_prompts=2)
    result = sched.run_round()
    assert [t["traj"]["q"] for t in result.batch] == [0, 1]
    assert result.cancelled == 2
    assert result.deferred == 2
    # Extras were deferred in admission order.
    assert stream.take(2) == [{"q": 2}, {"q": 3}]


def test_round_replaces_rejected_prompt():
    # With an extra prompt in flight, the rejection is absorbed by the extra.
    engine = FakeEngine(lambda p: 1.0, results={0: None})
    stream = PromptStream([{"q": i} for i in range(4)], cycle=False)
    sched = _scheduler(engine, stream, batch_size=1, extra_prompts=1)
    result = sched.run_round()
    assert result.failed == 1
    assert result.batch == [{"traj": {"q": 1}}]
    assert result.prompts == [{"q": 1}]

    # Without an extra prompt, a replacement is pulled from the stream.
    engine2 = FakeEngine(lambda p: 1.0, results={0: None})
    stream2 = PromptStream([{"q": i} for i in range(4)], cycle=False)
    sched2 = _scheduler(engine2, stream2, batch_size=1, extra_prompts=0)
    result2 = sched2.run_round()
    assert result2.failed == 1
    assert result2.batch == [{"traj": {"q": 1}}]
    assert result2.prompts == [{"q": 1}]


def test_round_raises_when_stream_exhausted():
    engine = FakeEngine(lambda p: 1.0)
    stream = PromptStream([{"q": 0}], cycle=False)
    sched = _scheduler(engine, stream, batch_size=2, extra_prompts=0)
    with pytest.raises(RuntimeError):
        sched.run_round()


def test_round_wait_timeout_raises():
    engine = FakeEngine(lambda p: 100.0)
    stream = PromptStream([{"q": i} for i in range(3)], cycle=True)
    sched = _scheduler(engine, stream, batch_size=1, extra_prompts=0, wait_timeout=0.5)
    with pytest.raises(TimeoutError):
        sched.run_round()


def test_round_unquiesced_when_loser_ignores_cancel():
    engine = FakeEngine(lambda p: 5.0, ignore_cancel=True)
    stream = PromptStream([{"q": i} for i in range(4)], cycle=True)
    sched = _scheduler(engine, stream, batch_size=1, extra_prompts=1)
    # No task ever becomes ready -> wait_timeout would raise; make p0 ready.
    engine.latency = lambda p: 0.5 if p["q"] == 0 else 50.0
    result = sched.run_round()
    assert result.cancelled == 1
    assert result.quiesced is False


def test_sample_packed_round_one_shot():
    engine = FakeEngine(lambda p: 1.0)
    stream = PromptStream([{"q": i} for i in range(3)], cycle=True)
    result = sample_packed_round(
        stream,
        submit=engine.submit,
        wait=engine.wait,
        cancel=engine.cancel,
        batch_size=2,
        extra_prompts=0,
        extra_samples=1,
        poll_interval=0.1,
    )
    assert len(result.batch) == 2
    with pytest.raises(ValueError):
        sample_packed_round(
            stream,
            submit=engine.submit,
            wait=engine.wait,
            cancel=engine.cancel,
            batch_size=2,
            extra_samples=-1,
        )


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))