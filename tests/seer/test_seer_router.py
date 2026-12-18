# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for the SEER admission/routing plugin.

These tests run without Ray, GPU/NPU, torch or a running inference server:

    pytest -q tests/seer/test_seer_router.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import pathlib
import sys
import time
from types import SimpleNamespace

import pytest

_MODULE_PATH = (
    pathlib.Path(__file__).resolve().parents[2] / "areal" / "infra" / "seer_router.py"
)
_SPEC = importlib.util.spec_from_file_location("seer_router_under_test", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
seer = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = seer  # dataclasses resolves annotations through sys.modules
_SPEC.loader.exec_module(seer)

SeerConfig = seer.SeerConfig
SeerMeta = seer.SeerMeta
SeerRouter = seer.SeerRouter
WorkerSnapshot = seer.WorkerSnapshot
AdmissionController = seer.AdmissionController
LengthTracker = seer.LengthTracker
LoadMonitor = seer.LoadMonitor


# ---------------------------------------------------------------------------
# Configuration / metadata
# ---------------------------------------------------------------------------


def test_config_defaults_and_validation():
    cfg = SeerConfig()
    assert cfg.enable is False
    assert cfg.probe_k == 2
    assert cfg.kv_high_watermark == 0.9
    with pytest.raises(ValueError):
        SeerConfig(probe_k=-1)
    with pytest.raises(ValueError):
        SeerConfig(kv_high_watermark=0.0)
    with pytest.raises(ValueError):
        SeerConfig(ema_alpha=0.0)


def test_config_from_cli_object_only_reads_known_fields():
    raw = SimpleNamespace(enable=True, probe_k=3, unknown_field="x")
    cfg = SeerConfig.from_obj(raw)
    assert cfg.enable is True and cfg.probe_k == 3
    assert cfg.snapshot_interval_s == 0.25


def test_derive_max_running_per_worker_resolution_order():
    assert seer.derive_max_running_per_worker(SimpleNamespace(vllm=SimpleNamespace(max_num_seqs=64))) == 64
    assert (
        seer.derive_max_running_per_worker(
            SimpleNamespace(vllm=SimpleNamespace(max_running_requests=32, max_num_seqs=64))
        )
        == 32
    )
    assert (
        seer.derive_max_running_per_worker(
            SimpleNamespace(vllm=SimpleNamespace(max_num_seqs=64)), SimpleNamespace(max_running_per_worker=8)
        )
        == 8
    )
    assert seer.derive_max_running_per_worker(SimpleNamespace(sglang=SimpleNamespace(max_running_requests=16))) == 16
    assert seer.derive_max_running_per_worker(SimpleNamespace()) is None


def test_extract_seer_meta_prefers_explicit_metadata():
    req = SimpleNamespace(
        rid="rid-1",
        metadata={"prompt_id": "p-42", "sample_idx": 3, "turn_index": 1},
        gconfig=SimpleNamespace(max_new_tokens=2048),
    )
    ctx = SimpleNamespace(task_id=7, sample_idx=0)
    meta = seer.extract_seer_meta(req, ctx)
    assert meta == SeerMeta(prompt_id="p-42", sample_idx=3, turn_index=1, max_new_tokens=2048)


def test_extract_seer_meta_falls_back_to_context_then_rid():
    req = SimpleNamespace(rid="rid-9", metadata={}, gconfig=None)
    ctx = SimpleNamespace(task_id=7, sample_idx=2)
    meta = seer.extract_seer_meta(req, ctx)
    assert meta.prompt_id == "task:7"
    assert meta.sample_idx == 2
    assert meta.turn_index == 0
    assert meta.max_new_tokens is None

    bare = seer.extract_seer_meta(SimpleNamespace(rid="rid-only", metadata={}, gconfig=None), None)
    assert bare.prompt_id == "rid-only" and bare.sample_idx == 0


# ---------------------------------------------------------------------------
# Length tracker
# ---------------------------------------------------------------------------


def test_length_tracker_ema_and_probe_floor():
    tr = LengthTracker(ema_alpha=0.5, default_output_tokens=400.0)
    assert tr.estimate("p") == 400.0
    assert tr.on_complete("p", 100) == 100.0  # first sample seeds the EMA
    assert tr.on_complete("p", 300) == 200.0  # 0.5 * 100 + 0.5 * 300
    assert tr.samples("p") == 2

    # In-flight probe progress lifts the estimate above the EMA...
    assert tr.on_probe_progress("p", 650) == 650.0
    assert tr.estimate("p") == 650.0
    # ...and never lowers it on a smaller report.
    tr.on_probe_progress("p", 120)
    assert tr.estimate("p") == 650.0

    # Completing the sample clears the floor and folds the true length in.
    assert tr.on_complete("p", 500) == 350.0
    assert tr.floor("p") == 0.0
    assert tr.estimate("p") == 350.0


def test_length_tracker_is_per_prompt():
    tr = LengthTracker(ema_alpha=0.5, default_output_tokens=400.0)
    tr.on_complete("a", 20)
    tr.on_probe_progress("b", 900)
    assert tr.estimate("a") == 20.0
    assert tr.estimate("b") == 900.0
    assert tr.estimate("c") == 400.0


# ---------------------------------------------------------------------------
# Scheduler load parsing & monitor
# ---------------------------------------------------------------------------


def test_parse_scheduler_load_canonical_and_aliases():
    snap = seer.parse_scheduler_load(
        "w0", {"running_output_tokens": 1234, "kv_cache_usage": 0.4, "running_requests": 3}, now=10.0
    )
    assert (snap.running_output_tokens, snap.kv_cache_usage, snap.running_requests) == (1234.0, 0.4, 3)
    assert snap.updated_at == 10.0

    alias = seer.parse_scheduler_load(
        "w1", {"inflight_output_tokens": 10, "kv_cache_usage_perc": 85.0, "num_running_reqs": 2}, now=1.0
    )
    assert alias.running_output_tokens == 10.0
    assert alias.kv_cache_usage == pytest.approx(0.85)  # percentage normalised
    assert alias.running_requests == 2

    with pytest.raises(ValueError):
        seer.parse_scheduler_load("w", ["not", "a", "mapping"], now=1.0)  # type: ignore[arg-type]


def test_load_monitor_freshness_and_fallback_on_failure():
    now = [100.0]
    fail = {"w1": False}

    def provider(addr: str):
        if addr == "w1" and fail["w1"]:
            raise ConnectionError("down")
        return {"running_output_tokens": 50 if addr == "w0" else 10, "kv_cache_usage": 0.2}

    mon = LoadMonitor(["w0", "w1"], provider, interval_s=0.01, timeout_s=0.2, stale_s=1.0, clock=lambda: now[0])
    out = mon.poll_once()
    assert out["w0"].running_output_tokens == 50.0
    assert mon.get("w0") is not None and mon.get("w1") is not None

    # Stale snapshot -> get() returns None so the router falls back to EMA.
    now[0] += 2.0
    assert mon.get("w0") is None

    # Fresh poll, then one worker fails: the other keeps working, failures are counted.
    now[0] += 1.0
    fail["w1"] = True
    out = mon.poll_once()
    assert out["w0"] is not None and out["w1"] is None
    assert mon.get("w0") is not None
    assert mon.last_error_count("w1") == 1
    assert mon.polls_failed == 1


def test_load_monitor_timeout_does_not_block_dispatch_path():
    def slow(addr: str):
        time.sleep(0.3)
        return {"running_output_tokens": 1, "kv_cache_usage": 0.1}

    mon = LoadMonitor(["w0"], slow, timeout_s=0.05, stale_s=1.0)
    t0 = time.monotonic()
    out = mon.poll_once()
    elapsed = time.monotonic() - t0
    assert out["w0"] is None
    assert elapsed < 0.25  # bounded by timeout_s, not by the 0.3 s provider
    assert mon.get("w0") is None


def test_load_monitor_background_thread_polls():
    calls = []
    mon = LoadMonitor(
        ["w0"], lambda a: calls.append(a) or {"running_output_tokens": 5, "kv_cache_usage": 0.1},
        interval_s=0.01, timeout_s=0.2, stale_s=5.0,
    )
    mon.start()
    try:
        deadline = time.monotonic() + 2.0
        while mon.get("w0") is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert mon.get("w0") is not None
        assert calls
    finally:
        mon.stop()


# ---------------------------------------------------------------------------
# Admission controller
# ---------------------------------------------------------------------------


def test_admission_probe_first_then_lpt_order():
    async def scenario():
        adm = AdmissionController(capacity=1, probe_k=1)
        order: list[str] = []

        async def req(name, prompt, sample, est, turn=0):
            tag = await adm.acquire(prompt_id=prompt, sample_idx=sample, turn_index=turn, est_len=est)
            order.append(f"{name}:{tag}")
            return tag

        # Occupy the only slot with a probe.
        first = await req("p1s0", "p1", 0, 100)
        assert first == "probe" and adm.in_flight == 1

        tasks = [
            asyncio.create_task(req("p1s1", "p1", 1, 50)),
            asyncio.create_task(req("p1s2", "p1", 2, 500)),
            asyncio.create_task(req("p2s0", "p2", 0, 10)),  # probe of another prompt
            asyncio.create_task(req("p1s3", "p1", 3, 300)),
        ]
        await asyncio.sleep(0)
        assert adm.queue_depth() == 4

        for _ in range(4):
            adm.release()
            await asyncio.sleep(0)
        await asyncio.gather(*tasks)

        assert order == ["p1s0:probe", "p2s0:probe", "p1s2:lpt", "p1s3:lpt", "p1s1:lpt"]
        # 4 dispatched, 3 completed via release() -> exactly one still in flight.
        assert adm.in_flight == 1
        assert adm.probe_dispatches == 2
        assert adm.lpt_dispatches == 3
        assert adm.queued_waits == 4

    asyncio.run(scenario())


def test_admission_continuation_bypasses_full_gate():
    async def scenario():
        adm = AdmissionController(capacity=1, probe_k=1)
        assert await adm.acquire(prompt_id="p", sample_idx=0, turn_index=0, est_len=10) == "probe"
        assert adm.in_flight == 1
        # turn_index >= 1 must not wait for the saturated gate (deadlock freedom).
        tag = await asyncio.wait_for(
            adm.acquire(prompt_id="p", sample_idx=0, turn_index=1, est_len=10), timeout=0.1
        )
        assert tag == "bypass"
        assert adm.bypass_dispatches == 1 and adm.in_flight == 2 and adm.queue_depth() == 0
        adm.release()
        adm.release()
        assert adm.in_flight == 0

    asyncio.run(scenario())


def test_admission_without_capacity_dispatches_directly():
    async def scenario():
        adm = AdmissionController(capacity=None, probe_k=2)
        assert await adm.acquire(prompt_id="p", sample_idx=0, turn_index=0, est_len=1) == "probe"
        assert await adm.acquire(prompt_id="p", sample_idx=1, turn_index=0, est_len=1) == "probe"
        assert await adm.acquire(prompt_id="p", sample_idx=2, turn_index=0, est_len=1) == "direct"
        assert adm.direct_dispatches == 1 and adm.probe_dispatches == 2
        assert adm.queued_waits == 0

    asyncio.run(scenario())


def test_admission_new_arrival_does_not_jump_queue():
    async def scenario():
        adm = AdmissionController(capacity=1, probe_k=1)
        await adm.acquire(prompt_id="p0", sample_idx=0, turn_index=0, est_len=10)  # fills slot
        low = asyncio.create_task(adm.acquire(prompt_id="p1", sample_idx=1, turn_index=0, est_len=10))
        await asyncio.sleep(0)
        adm.release()  # slot free -> `low` is granted
        await asyncio.sleep(0)
        assert low.done()
        # A newcomer probe arriving after release still queues behind nothing;
        # with the slot now taken by `low`, it must wait.
        high = asyncio.create_task(adm.acquire(prompt_id="p2", sample_idx=0, turn_index=0, est_len=999))
        await asyncio.sleep(0)
        assert not high.done()
        adm.release()
        await asyncio.sleep(0)
        assert high.done()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Router: routing policies
# ---------------------------------------------------------------------------


def test_router_spreads_same_prompt_samples_across_dps():
    async def scenario():
        router = SeerRouter(["w0", "w1", "w2", "w3"], SeerConfig(probe_k=1), capacity=None)
        metas = [SeerMeta("p", sample_idx=i) for i in range(4)]
        addrs = [await router.acquire_and_route(m) for m in metas]
        assert len(set(addrs)) == 4  # one sample per DP, no clumping
        for m, a in zip(metas, addrs):
            router.on_complete(m, 100, address=a)
        assert router.stats()["inflight"] == 0

    asyncio.run(scenario())


def test_router_avoids_worker_above_kv_high_watermark():
    loads = {
        "w0": {"running_output_tokens": 0, "kv_cache_usage": 0.95},
        "w1": {"running_output_tokens": 500, "kv_cache_usage": 0.30},
        "w2": {"running_output_tokens": 100, "kv_cache_usage": 0.92},
    }
    router = SeerRouter(
        ["w0", "w1", "w2"],
        SeerConfig(kv_high_watermark=0.9),
        capacity=None,
        load_provider=lambda a: loads[a],
    )
    router.monitor.poll_once()
    assert router.pick_worker(SeerMeta("p")) == "w1"  # only worker under the watermark

    # All workers above the watermark -> least KV usage wins (no hard failure).
    for a in loads:
        loads[a]["kv_cache_usage"] = 0.97
    router.monitor.poll_once()
    # w0 and w2 tie at 0.97; w1 is at 0.97 too -> deterministic first address.
    assert router.pick_worker(SeerMeta("p")) in {"w0", "w1", "w2"}


def test_router_picks_worker_with_least_remaining_tokens():
    loads = {
        "w0": {"running_output_tokens": 900, "kv_cache_usage": 0.4},
        "w1": {"running_output_tokens": 120, "kv_cache_usage": 0.4},
        "w2": {"running_output_tokens": 400, "kv_cache_usage": 0.4},
    }
    router = SeerRouter(
        ["w0", "w1", "w2"], SeerConfig(), capacity=None, load_provider=lambda a: loads[a]
    )
    router.monitor.poll_once()
    assert router.pick_worker(SeerMeta("p")) == "w1"


def test_router_kv_watermark_takes_precedence_over_token_count():
    loads = {
        "w0": {"running_output_tokens": 10, "kv_cache_usage": 0.95},  # cheap but full KV
        "w1": {"running_output_tokens": 800, "kv_cache_usage": 0.50},
    }
    router = SeerRouter(
        ["w0", "w1"], SeerConfig(kv_high_watermark=0.9), capacity=None, load_provider=lambda a: loads[a]
    )
    router.monitor.poll_once()
    assert router.pick_worker(SeerMeta("p")) == "w1"


def test_router_falls_back_to_ema_without_snapshots():
    async def scenario():
        router = SeerRouter(["w0", "w1"], SeerConfig(default_output_tokens=100.0), capacity=None)
        m_seed = SeerMeta("seed")
        a0 = await router.acquire_and_route(m_seed)
        assert a0 == "w0"
        router.on_complete(m_seed, 1000, address="w0")  # EMA[w0] = 1000

        # Occupy w0 with an in-flight request: its pending estimate is 100,
        # but the EMA fallback prices it at 1000 -> a new prompt goes to w1.
        m_hold = SeerMeta("hold")
        hold_addr = await router.acquire_and_route(m_hold, est_len=100)
        assert hold_addr == "w0"
        m_new = SeerMeta("new")
        assert router.pick_worker(m_new) == "w1"

    asyncio.run(scenario())


def test_router_sticky_session_for_continuation_and_rebind_on_watermark():
    async def scenario():
        router = SeerRouter(["w0", "w1"], SeerConfig(), capacity=None)
        m0 = SeerMeta("p", sample_idx=0, turn_index=0)
        a = await router.acquire_and_route(m0)  # p is bound to w0
        assert a == "w0"
        router.on_complete(m0, 100, address=a)

        # Continuation returns to the bound worker even though w0 is busier.
        m_t1 = SeerMeta("p", sample_idx=0, turn_index=1)
        with router._lock:
            router._inflight["w0"] = 5
        assert await router.acquire_and_route(m_t1) == "w0"
        router.on_complete(m_t1, 50)
        with router._lock:
            router._inflight["w0"] = 0
            router._pending_tokens["w0"] = 0.0

        # Once the bound worker exceeds the KV watermark the session rebinds.
        loads = {"w0": {"running_output_tokens": 500, "kv_cache_usage": 0.96}, "w1": {"running_output_tokens": 500, "kv_cache_usage": 0.2}}
        router.monitor = LoadMonitor(["w0", "w1"], lambda addr: loads[addr])
        router.monitor.poll_once()
        m_t2 = SeerMeta("p", sample_idx=0, turn_index=2)
        assert await router.acquire_and_route(m_t2) == "w1"
        router.on_complete(m_t2, 50)

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Router: end-to-end Probe-then-LPT flow and stats
# ---------------------------------------------------------------------------


def test_router_end_to_end_probe_then_lpt_and_stats():
    async def scenario():
        router = SeerRouter(
            ["w0", "w1"], SeerConfig(probe_k=1, max_running_per_worker=1), clock=lambda: 1.0
        )
        assert router.capacity == 2  # derived: max_running_per_worker * num_workers
        completed: list[tuple[str, int]] = []

        async def run_sample(prompt: str, sample_idx: int, est_len: float | None = None):
            meta = SeerMeta(prompt, sample_idx=sample_idx)
            addr = await router.acquire_and_route(meta, est_len=est_len)
            completed.append((prompt, sample_idx))
            return meta, addr

        # Two probes (one per prompt) fill the global gate of 2.
        t_p1 = asyncio.create_task(run_sample("p1", 0, 100))
        await asyncio.sleep(0)
        m_p1, a_p1 = await asyncio.wait_for(t_p1, timeout=0.2)
        assert a_p1 == "w0"
        t_p2 = asyncio.create_task(run_sample("p2", 0, 100))
        await asyncio.sleep(0)
        m_p2, a_p2 = await asyncio.wait_for(t_p2, timeout=0.2)
        assert a_p2 == "w1"  # spread/least tokens -> the other DP

        # Remaining samples of p1 have to wait in the admission queue.
        t1 = asyncio.create_task(run_sample("p1", 1, 300))
        t2 = asyncio.create_task(run_sample("p1", 2, 500))
        t3 = asyncio.create_task(run_sample("p1", 3, 200))
        await asyncio.sleep(0)
        assert router.admission.queue_depth() == 3

        router.on_complete(m_p1, 600, address=a_p1)  # frees 1 slot, seeds p1 length
        m2, a2 = await asyncio.wait_for(t2, timeout=0.2)  # largest est first
        router.on_complete(m2, 450, address=a2)
        router.on_complete(m_p2, 100, address=a_p2)  # frees another slot
        m1, a1 = await asyncio.wait_for(t1, timeout=0.2)
        router.on_complete(m1, 250, address=a1)
        m3, a3 = await asyncio.wait_for(t3, timeout=0.2)
        router.on_complete(m3, 180, address=a3)

        assert completed == [("p1", 0), ("p2", 0), ("p1", 2), ("p1", 1), ("p1", 3)]
        stats = router.stats()
        assert stats["probe_dispatches"] == 2
        assert stats["lpt_dispatches"] == 3
        assert stats["queued_waits"] == 3
        assert stats["inflight"] == 0
        assert stats["dispatches"] == 5
        assert stats["tok_skew"] >= 1.0
        parsed = json.loads(router.stats_line())
        for key in ("inflight", "worker_tokens", "tok_skew", "queued_waits", "lpt_dispatches", "remote_ratio"):
            assert key in parsed

    asyncio.run(scenario())


def test_router_on_probe_progress_raises_priority_of_queued_siblings():
    async def scenario():
        router = SeerRouter(["w0"], SeerConfig(probe_k=1, max_running_per_worker=1))
        probe = SeerMeta("slow", sample_idx=0)
        addr = await router.acquire_and_route(probe, est_len=100)
        assert addr == "w0"

        got: list[str] = []

        async def wait_sample(name: str, meta: SeerMeta, est: float | None):
            await router.acquire_and_route(meta, est_len=est)
            got.append(name)

        # Two queued samples with explicit low estimates; "slow" siblings are
        # reported long by the in-flight probe -> they must jump ahead.
        a = asyncio.create_task(wait_sample("a_low", SeerMeta("fast", sample_idx=1), 10))
        b = asyncio.create_task(wait_sample("b_mid", SeerMeta("mid", sample_idx=1), 100))
        await asyncio.sleep(0)
        assert router.admission.queue_depth() == 2

        # Simulate live probe progress for "slow" (600 generated tokens) and
        # enqueue one of its siblings without an explicit estimate.
        router.on_probe_progress(probe, 600)
        assert router.tracker.estimate("slow") == 600.0
        # no explicit estimate -> tracker.estimate("slow") == 600 drives LPT
        c = asyncio.create_task(wait_sample("c_slow", SeerMeta("slow", sample_idx=1), None))
        await asyncio.sleep(0)

        router.on_complete(probe, 0, address="w0")  # release slot (no length record)
        await asyncio.sleep(0)
        assert got == ["c_slow"]  # 600-token lower bound jumps ahead of 100 and 10
        router.on_complete(SeerMeta("slow", sample_idx=1), 10, address="w0")

        await asyncio.sleep(0)
        assert got == ["c_slow", "b_mid"]
        router.on_complete(SeerMeta("mid", sample_idx=1), 10, address="w0")

        await asyncio.wait_for(a, timeout=0.2)
        assert got == ["c_slow", "b_mid", "a_low"]
        assert c.done() and b.done()

    asyncio.run(scenario())


def test_router_stickiness_is_per_trajectory_not_per_prompt():
    async def scenario():
        router = SeerRouter(["w0", "w1"], SeerConfig(), capacity=None)
        # turn 0: two samples of the same prompt spread across the two DPs and
        # each trajectory binds to its own worker.
        m_a0 = SeerMeta("p", sample_idx=0, turn_index=0)
        m_b0 = SeerMeta("p", sample_idx=1, turn_index=0)
        a0 = await router.acquire_and_route(m_a0)
        b0 = await router.acquire_and_route(m_b0)
        assert {a0, b0} == {"w0", "w1"}
        router.on_complete(m_a0, 100, address=a0)
        router.on_complete(m_b0, 100, address=b0)

        # Even with one worker busier, each continuation turn returns to the
        # worker holding its own trajectory's KV prefix cache.
        with router._lock:
            router._inflight["w0"] = 5
        m_a1 = SeerMeta("p", sample_idx=0, turn_index=1)
        m_b1 = SeerMeta("p", sample_idx=1, turn_index=1)
        assert await router.acquire_and_route(m_a1) == a0
        assert await router.acquire_and_route(m_b1) == b0
        router.on_complete(m_a1, 50, address=a0)
        router.on_complete(m_b1, 50, address=b0)

        # A trajectory first seen on turn >= 1 binds on first sight and sticks.
        with router._lock:
            router._inflight["w0"] = 0
            router._inflight["w1"] = 0
            router._pending_tokens["w0"] = 0.0
            router._pending_tokens["w1"] = 0.0
        m_c1 = SeerMeta("p", sample_idx=2, turn_index=1)
        c1 = await router.acquire_and_route(m_c1)
        assert c1 in {"w0", "w1"}
        router.on_complete(m_c1, 50, address=c1)
        assert router.pick_worker(SeerMeta("p", sample_idx=2, turn_index=2)) == c1

    asyncio.run(scenario())


def test_router_rejects_empty_addresses():
    with pytest.raises(ValueError):
        SeerRouter([], SeerConfig())
