# SPDX-License-Identifier: Apache-2.0
"""SEER: online length-aware admission and routing plugin for synchronous AReaL.

SEER (Probe-then-LPT) is an opt-in plugin for the rollout routing layer. It only
changes *which* inference DP (inference server) and *in what order* requests of
one synchronous step are dispatched. It never drops, truncates or defers a
sample beyond the current step, and it never changes sampling semantics.

Design pillars (see ``docs/seer/DESIGN.md``):

* :class:`AdmissionController` -- per-step global concurrency gate driven by
  ``max_running_per_worker * num_workers``. Probe samples (``sample_idx <
  probe_k``) are admitted first; remaining first-turn samples are admitted in
  LPT order (largest online-estimated generation length first). Continuation
  turns (``turn_index >= 1``) bypass the gate so multi-turn dependencies can
  never deadlock.
* :class:`LoadMonitor` -- background polling of each worker's read-only
  ``get_scheduler_load`` endpoint with a short timeout. Failures are silent and
  turn into a fallback path (EMA estimate), never into an exception on the
  dispatch hot path.
* :class:`LengthTracker` -- online per-prompt length estimate: completed
  samples update an EMA; in-flight probe progress raises a lower bound so long
  tail prompts float to the head of the LPT queue.
* :class:`SeerRouter` -- orchestration: admission -> per-trajectory session
  stickiness -> KV high-watermark avoidance -> cross-DP spread for the same
  prompt -> least remaining tokens. Stickiness is bound per trajectory
  ``(prompt_id, sample_idx)`` so each sample keeps its own KV prefix cache
  while sibling samples keep spreading across DPs on continuation turns.

The module only depends on the Python standard library so it can be unit tested
without Ray, GPU/NPU or a running inference server.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Sequence

__all__ = [
    "AdmissionController",
    "LengthTracker",
    "LoadMonitor",
    "SeerConfig",
    "SeerMeta",
    "SeerRouter",
    "WorkerSnapshot",
    "derive_max_running_per_worker",
    "extract_seer_meta",
    "fetch_scheduler_load",
    "parse_scheduler_load",
]

# Default endpoint exposed by the vLLM-Ascend worker (lightweight read-only
# scheduler snapshot: running_output_tokens + kv_cache_usage).
DEFAULT_LOAD_ENDPOINT = "/get_scheduler_load"
_ROUND_ROBIN = itertools.count()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


@dataclass
class SeerConfig:
    """Plugin configuration (mirrors ``SeerRouterConfig`` in ``areal.api.cli_args``)."""

    enable: bool = False
    probe_k: int = 2
    kv_high_watermark: float = 0.9
    snapshot_interval_s: float = 0.25
    snapshot_timeout_s: float = 0.25
    snapshot_stale_s: float = 2.0
    ema_alpha: float = 0.3
    default_output_tokens: float = 512.0
    max_running_per_worker: int | None = None
    stats_log_interval_s: float = 10.0
    load_endpoint: str = DEFAULT_LOAD_ENDPOINT

    def __post_init__(self) -> None:
        if self.probe_k < 0:
            raise ValueError("seer_router.probe_k must be >= 0")
        if not (0.0 < self.kv_high_watermark <= 1.0):
            raise ValueError("seer_router.kv_high_watermark must be in (0, 1]")
        if not (0.0 < self.ema_alpha <= 1.0):
            raise ValueError("seer_router.ema_alpha must be in (0, 1]")
        if self.snapshot_interval_s <= 0 or self.snapshot_timeout_s <= 0:
            raise ValueError("seer snapshot interval/timeout must be positive")
        if self.default_output_tokens <= 0:
            raise ValueError("seer default_output_tokens must be positive")
        if self.max_running_per_worker is not None and self.max_running_per_worker <= 0:
            raise ValueError("seer max_running_per_worker must be positive")

    @classmethod
    def from_obj(cls, obj: Any) -> "SeerConfig":
        """Build from a CLI config object (dataclass / namespace / mapping)."""
        kwargs: dict[str, Any] = {}
        for name in cls.__dataclass_fields__:  # type: ignore[attr-defined]
            value = _get(obj, name, None)
            if value is not None:
                kwargs[name] = value
        return cls(**kwargs)


def derive_max_running_per_worker(config: Any, seer_cfg: Any = None) -> int | None:
    """Derive the per-worker concurrency cap from inference engine config.

    Resolution order: explicit ``seer_router.max_running_per_worker`` ->
    ``vllm.max_running_requests`` -> ``vllm.max_num_seqs`` ->
    ``sglang.max_running_requests`` -> ``max_running_requests`` on the engine
    config itself. ``None`` means "cannot derive" and disables queueing (the
    router still balances load and spreads samples).
    """
    explicit = _get(seer_cfg, "max_running_per_worker", None)
    if explicit is None:
        explicit = _get(_get(config, "seer_router", None), "max_running_per_worker", None)
    if explicit:
        return int(explicit)
    for container in ("vllm", "sglang"):
        sub = _get(config, container, None)
        for key in ("max_running_requests", "max_num_seqs"):
            value = _get(sub, key, None)
            if value:
                return int(value)
    for key in ("max_running_requests", "max_num_seqs"):
        value = _get(config, key, None)
        if value:
            return int(value)
    return None


# ---------------------------------------------------------------------------
# Request metadata
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SeerMeta:
    """Routing metadata carried by one ``ModelRequest``."""

    prompt_id: str
    sample_idx: int = 0
    turn_index: int = 0
    max_new_tokens: int | None = None

    @property
    def is_continuation(self) -> bool:
        return self.turn_index >= 1

    @property
    def trajectory_key(self) -> tuple[str, int]:
        """Per-trajectory stickiness key: one KV prefix per sample trajectory."""
        return (self.prompt_id, self.sample_idx)


def _as_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def extract_seer_meta(
    req: Any,
    context: Any = None,
    *,
    default_prompt_id: str | None = None,
) -> SeerMeta:
    """Extract SEER metadata from a ``ModelRequest`` and its workflow context.

    Explicit ``req.metadata["prompt_id" | "sample_idx" | "turn_index"]`` wins;
    missing fields fall back to the workflow context (``task_id`` /
    ``sample_idx``) and finally to the request id / zero.
    """

    meta = _get(req, "metadata", None) or {}
    ctx = context

    def pick(*names: str) -> Any:
        for name in names:
            if name in meta and meta[name] is not None:
                return meta[name]
        return None

    prompt_id = pick("prompt_id", "seer_prompt_id", "task_id")
    if prompt_id is None and ctx is not None:
        task_id = _get(ctx, "task_id", None)
        if task_id is not None:
            prompt_id = f"task:{task_id}"
    if prompt_id is None and ctx is not None:
        group_exec = _get(ctx, "group_execution_id", None)
        if group_exec is not None:
            prompt_id = str(group_exec)
    if prompt_id is None:
        prompt_id = default_prompt_id or str(_get(req, "rid", "unknown"))

    sample_idx = pick("sample_idx", "seer_sample_idx")
    if sample_idx is None and ctx is not None:
        sample_idx = _get(ctx, "sample_idx", None)

    turn_index = pick("turn_index", "seer_turn_index")

    max_new = _get(_get(req, "gconfig", None), "max_new_tokens", None)

    return SeerMeta(
        prompt_id=str(prompt_id),
        sample_idx=_as_int(sample_idx, 0),
        turn_index=_as_int(turn_index, 0),
        max_new_tokens=_as_int(max_new, 0) or None,
    )


# ---------------------------------------------------------------------------
# Online length estimation
# ---------------------------------------------------------------------------


class LengthTracker:
    """Per-prompt online generation-length estimator.

    * completed samples update an EMA of ``completion_tokens``;
    * in-flight probe progress raises a per-prompt lower bound (``floor``) so
      a long-tail prompt's queued siblings are scheduled earlier (LPT);
    * when a prompt has no record yet the global ``default_output_tokens`` is
      used.
    """

    def __init__(self, ema_alpha: float = 0.3, default_output_tokens: float = 512.0):
        self.ema_alpha = float(ema_alpha)
        self.default_output_tokens = float(default_output_tokens)
        self._ema: dict[str, float] = {}
        self._floor: dict[str, float] = {}
        self._samples: dict[str, int] = {}
        self._lock = threading.Lock()

    def estimate(self, prompt_id: str) -> float:
        with self._lock:
            ema = self._ema.get(prompt_id, self.default_output_tokens)
            floor = self._floor.get(prompt_id, 0.0)
            return max(ema, floor)

    def on_probe_progress(self, prompt_id: str, generated_tokens: float) -> float:
        """Raise the lower bound of ``prompt_id`` from an in-flight probe."""
        generated_tokens = max(0.0, float(generated_tokens))
        with self._lock:
            floor = max(self._floor.get(prompt_id, 0.0), generated_tokens)
            self._floor[prompt_id] = floor
            return max(self._ema.get(prompt_id, self.default_output_tokens), floor)

    def on_complete(self, prompt_id: str, completion_tokens: float) -> float:
        """Record the final generation length of one finished sample."""
        completion_tokens = max(0.0, float(completion_tokens))
        with self._lock:
            prev = self._ema.get(prompt_id)
            if prev is None:
                new = completion_tokens
            else:
                a = self.ema_alpha
                new = (1.0 - a) * prev + a * completion_tokens
            self._ema[prompt_id] = new
            self._samples[prompt_id] = self._samples.get(prompt_id, 0) + 1
            self._floor.pop(prompt_id, None)
            return new

    def samples(self, prompt_id: str) -> int:
        with self._lock:
            return self._samples.get(prompt_id, 0)

    def floor(self, prompt_id: str) -> float:
        with self._lock:
            return self._floor.get(prompt_id, 0.0)


# ---------------------------------------------------------------------------
# Scheduler load snapshots (vLLM ``get_scheduler_load``)
# ---------------------------------------------------------------------------


@dataclass
class WorkerSnapshot:
    address: str
    running_output_tokens: float = 0.0
    kv_cache_usage: float = 0.0
    running_requests: int = 0
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _first(payload: Mapping[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in payload and payload[name] is not None:
            return payload[name]
    return default


def parse_scheduler_load(address: str, payload: Mapping[str, Any], now: float) -> WorkerSnapshot:
    """Parse a vLLM scheduler-load payload tolerantly.

    Accepts the canonical keys (``running_output_tokens`` / ``kv_cache_usage``)
    and common vLLM metric aliases. Percentage-style KV values (> 1.0) are
    normalised to the [0, 1] range.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("scheduler load payload must be a mapping")
    tokens = _first(
        payload,
        "running_output_tokens",
        "inflight_output_tokens",
        "num_running_output_tokens",
        default=0,
    )
    kv = _first(
        payload,
        "kv_cache_usage",
        "kv_cache_utilization",
        "kv_cache_usage_perc",
        "gpu_cache_usage_perc",
        default=0.0,
    )
    running = _first(
        payload,
        "running_requests",
        "num_running_reqs",
        "running",
        "inflight_requests",
        default=0,
    )
    kv_f = float(kv)
    if kv_f > 1.0:
        kv_f = kv_f / 100.0
    return WorkerSnapshot(
        address=address,
        running_output_tokens=max(0.0, float(tokens)),
        kv_cache_usage=min(1.0, max(0.0, kv_f)),
        running_requests=max(0, _as_int(running, 0)),
        updated_at=now,
    )


def fetch_scheduler_load(
    address: str,
    timeout_s: float = 0.25,
    endpoint: str = DEFAULT_LOAD_ENDPOINT,
    *,
    scheme: str = "http",
    clock: Callable[[], float] = time.monotonic,
) -> WorkerSnapshot:
    """One blocking GET to ``<scheme>://<address><endpoint>`` with a hard timeout."""
    url = f"{scheme}://{address}{endpoint}"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
        payload = json.loads(resp.read().decode("utf-8"))
    return parse_scheduler_load(address, payload, clock())


class LoadMonitor:
    """Background poller of worker load snapshots.

    Every failure mode (connection error, HTTP error, timeout, malformed JSON)
    is swallowed on purpose: a worker without a fresh snapshot simply falls
    back to the router's EMA estimate. ``snapshots`` never blocks the dispatch
    hot path.
    """

    def __init__(
        self,
        addresses: Sequence[str],
        provider: Callable[[str], WorkerSnapshot] | None = None,
        *,
        interval_s: float = 0.25,
        timeout_s: float = 0.25,
        stale_s: float = 2.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.addresses = list(addresses)
        self.provider = provider or (lambda addr: fetch_scheduler_load(addr, timeout_s))
        self.interval_s = float(interval_s)
        self.timeout_s = float(timeout_s)
        self.stale_s = float(stale_s)
        self.clock = clock
        self._snapshots: dict[str, WorkerSnapshot] = {}
        self._errors: dict[str, int] = {a: 0 for a in self.addresses}
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.polls_ok = 0
        self.polls_failed = 0
        self._executor = None

    # -- polling ---------------------------------------------------------
    def _poll_one(self, address: str) -> WorkerSnapshot | None:
        try:
            snap = self.provider(address)
        except Exception:  # noqa: BLE001 - failures must stay silent
            with self._lock:
                self._errors[address] = self._errors.get(address, 0) + 1
                self.polls_failed += 1
            return None
        if isinstance(snap, Mapping):  # tolerate dict-returning providers
            snap = parse_scheduler_load(address, snap, self.clock())
        if not isinstance(snap, WorkerSnapshot):
            with self._lock:
                self.polls_failed += 1
                self._errors[address] = self._errors.get(address, 0) + 1
            return None
        if not snap.updated_at:
            snap.updated_at = self.clock()
        with self._lock:
            self._snapshots[address] = snap
            self.polls_ok += 1
        return snap

    def poll_once(self) -> dict[str, WorkerSnapshot | None]:
        """Poll every worker once, enforcing ``timeout_s`` per worker."""
        from concurrent.futures import ThreadPoolExecutor

        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=max(1, len(self.addresses)),
                thread_name_prefix="seer-load",
            )
        futures = {
            addr: self._executor.submit(self._poll_one, addr) for addr in self.addresses
        }
        out: dict[str, WorkerSnapshot | None] = {}
        for addr, fut in futures.items():
            try:
                out[addr] = fut.result(timeout=self.timeout_s)
            except Exception:  # timeout or provider crash -> fallback
                fut.cancel()
                with self._lock:
                    self._errors[addr] = self._errors.get(addr, 0) + 1
                    self.polls_failed += 1
                out[addr] = None
        return out

    def _run(self) -> None:
        while not self._stop.is_set():
            self.poll_once()
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="seer-load-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.timeout_s + 1.0)
            self._thread = None
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    # -- reading ---------------------------------------------------------
    def get(self, address: str) -> WorkerSnapshot | None:
        """Return a fresh snapshot for ``address`` or ``None`` (fallback)."""
        with self._lock:
            snap = self._snapshots.get(address)
        if snap is None:
            return None
        if self.clock() - snap.updated_at > self.stale_s:
            return None
        return snap

    def last_error_count(self, address: str) -> int:
        with self._lock:
            return self._errors.get(address, 0)


# ---------------------------------------------------------------------------
# Admission control (Probe-then-LPT)
# ---------------------------------------------------------------------------


@dataclass
class _Waiter:
    seq: int
    prompt_id: str
    sample_idx: int
    est_len: float
    is_probe: bool
    event: asyncio.Event = field(default_factory=asyncio.Event)
    tag: str = "lpt"


class AdmissionController:
    """Single-step admission queue: probes first, then LPT, continuations bypass.

    ``capacity`` is the global concurrency gate (``max_running_per_worker *
    num_workers``); ``None`` disables queueing (direct dispatch, still counted).
    A request is admitted immediately only if a slot is free *and* no queued
    waiter has higher priority, so the queue order is never inverted.
    """

    def __init__(self, capacity: int | None, probe_k: int = 2):
        if capacity is not None and capacity <= 0:
            raise ValueError("capacity must be positive or None")
        self.capacity = capacity
        self.probe_k = int(probe_k)
        self.in_flight = 0
        self._waiters: list[_Waiter] = []
        self._seq = itertools.count()
        self.queued_waits = 0
        self.probe_dispatches = 0
        self.lpt_dispatches = 0
        self.bypass_dispatches = 0
        self.direct_dispatches = 0
        self.max_queue_depth = 0

    @staticmethod
    def _key(w: _Waiter) -> tuple[int, float, int]:
        # Probes first (0), then longer estimates (LPT), then FIFO.
        return (0 if w.is_probe else 1, -w.est_len, w.seq)

    def queue_depth(self) -> int:
        return len(self._waiters)

    def _has_free_slot(self) -> bool:
        return self.capacity is None or self.in_flight < self.capacity

    async def acquire(
        self,
        *,
        prompt_id: str,
        sample_idx: int,
        turn_index: int,
        est_len: float,
    ) -> str:
        """Wait for admission; returns the dispatch tag used for stats."""
        # Continuation turns never queue (prevents multi-turn deadlock).
        if turn_index >= 1:
            self.in_flight += 1
            self.bypass_dispatches += 1
            return "bypass"

        is_probe = sample_idx < self.probe_k
        if self.capacity is None:
            self.in_flight += 1
            if is_probe:
                self.probe_dispatches += 1
                return "probe"
            self.direct_dispatches += 1
            return "direct"

        candidate = _Waiter(
            seq=next(self._seq),
            prompt_id=prompt_id,
            sample_idx=sample_idx,
            est_len=float(est_len),
            is_probe=is_probe,
        )
        # Fast path: free slot and nobody with higher priority is waiting.
        if self._has_free_slot() and (
            not self._waiters or self._key(candidate) < self._key(min(self._waiters, key=self._key))
        ):
            self.in_flight += 1
            return self._count_dispatch(candidate.is_probe)

        self._waiters.append(candidate)
        self.queued_waits += 1
        self.max_queue_depth = max(self.max_queue_depth, len(self._waiters))
        await candidate.event.wait()
        return candidate.tag

    def _count_dispatch(self, is_probe: bool, from_queue: bool = False) -> str:
        if is_probe:
            self.probe_dispatches += 1
            return "probe"
        if from_queue or self.capacity is not None:
            self.lpt_dispatches += 1
            return "lpt"
        self.direct_dispatches += 1
        return "direct"

    def _dispatch(self) -> None:
        while self._waiters and self._has_free_slot():
            best = min(self._waiters, key=self._key)
            self._waiters.remove(best)
            self.in_flight += 1
            best.tag = self._count_dispatch(best.is_probe, from_queue=True)
            best.event.set()

    def release(self) -> None:
        self.in_flight = max(0, self.in_flight - 1)
        self._dispatch()

    def snapshot(self) -> dict[str, int]:
        return dict(
            in_flight=self.in_flight,
            capacity=self.capacity if self.capacity is not None else -1,
            queue_depth=len(self._waiters),
            queued_waits=self.queued_waits,
            probe_dispatches=self.probe_dispatches,
            lpt_dispatches=self.lpt_dispatches,
            bypass_dispatches=self.bypass_dispatches,
            direct_dispatches=self.direct_dispatches,
            max_queue_depth=self.max_queue_depth,
        )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


class SeerRouter:
    """Online length-aware admission + cross-DP routing for one rollout worker."""

    def __init__(
        self,
        addresses: Sequence[str],
        config: SeerConfig | Any,
        *,
        capacity: int | None = None,
        load_provider: Callable[[str], WorkerSnapshot] | None = None,
        clock: Callable[[], float] = time.monotonic,
        logger: Any = None,
    ):
        if not addresses:
            raise ValueError("SeerRouter requires at least one inference worker address")
        self.config = config if isinstance(config, SeerConfig) else SeerConfig.from_obj(config)
        self.addresses = list(addresses)
        self.clock = clock
        self.logger = logger
        self._lock = threading.RLock()

        if capacity is None and self.config.max_running_per_worker:
            capacity = int(self.config.max_running_per_worker) * len(self.addresses)
        self.capacity = capacity
        self.admission = AdmissionController(self.capacity, self.config.probe_k)
        self.tracker = LengthTracker(
            self.config.ema_alpha, self.config.default_output_tokens
        )
        self.monitor = (
            LoadMonitor(
                self.addresses,
                load_provider,
                interval_s=self.config.snapshot_interval_s,
                timeout_s=self.config.snapshot_timeout_s,
                stale_s=self.config.snapshot_stale_s,
                clock=clock,
            )
            if load_provider is not None
            else None
        )

        # routing state
        self._binding: dict[tuple[str, int], str] = {}
        self._prompt_workers: dict[str, dict[str, int]] = {}
        self._inflight: dict[str, int] = {a: 0 for a in self.addresses}
        self._pending_tokens: dict[str, float] = {a: 0.0 for a in self.addresses}
        self._worker_ema: dict[str, float] = {}
        self._worker_ema_samples: dict[str, int] = {a: 0 for a in self.addresses}
        self._dispatches = 0
        self._remote_dispatches = 0
        self._rr_cursor = 0

    # -- lifecycle -------------------------------------------------------
    def start(self) -> None:
        if self.monitor is not None:
            self.monitor.start()

    def stop(self) -> None:
        if self.monitor is not None:
            self.monitor.stop()

    # -- helpers ---------------------------------------------------------
    def _fresh_snapshots(self) -> dict[str, WorkerSnapshot]:
        if self.monitor is None:
            return {}
        out: dict[str, WorkerSnapshot] = {}
        for addr in self.addresses:
            snap = self.monitor.get(addr)
            if snap is not None:
                out[addr] = snap
        return out

    def _fallback_tokens(self, address: str) -> float:
        """EMA-based in-flight remaining-token estimate (no snapshot needed)."""
        base = self._worker_ema.get(address, self.config.default_output_tokens)
        return float(base) * float(self._inflight.get(address, 0))

    def _effective_tokens(self, address: str, fresh: Mapping[str, WorkerSnapshot]) -> float:
        snap = fresh.get(address)
        pending_completed = self._pending_tokens.get(address, 0.0)
        if snap is not None:
            # Real scheduler figure plus tokens of requests not yet visible in
            # the snapshot (dispatched after the last poll).
            return float(snap.running_output_tokens)
        # EMA fallback: pending estimate tracks dispatched-but-unfinished work.
        return max(pending_completed, self._fallback_tokens(address))

    def pick_worker(self, meta: SeerMeta, est_len: float | None = None) -> str:
        """Select an inference worker for ``meta`` (pure function of state)."""
        with self._lock:
            fresh = self._fresh_snapshots()
            bound = self._binding.get(meta.trajectory_key)

            # 1) Session stickiness for multi-turn continuations. Keyed by
            #    (prompt_id, sample_idx): each trajectory returns to the worker
            #    that holds its own KV prefix cache; sibling samples are not
            #    collapsed onto one DP.
            if meta.is_continuation and bound in self.addresses:
                snap = fresh.get(bound)
                if snap is None or snap.kv_cache_usage < self.config.kv_high_watermark:
                    return bound

            candidates = list(self.addresses)

            # 2) KV high-watermark avoidance.
            if fresh:
                under = [
                    a
                    for a in candidates
                    if a not in fresh or fresh[a].kv_cache_usage < self.config.kv_high_watermark
                ]
                if under:
                    candidates = under
                else:
                    # Every fresh worker is above the watermark: least KV usage.
                    least = min(fresh[a].kv_cache_usage for a in candidates if a in fresh)
                    candidates = [
                        a for a in candidates if a not in fresh or fresh[a].kv_cache_usage == least
                    ]

            # 3) Same-prompt cross-DP spread: prefer workers not yet hosting
            #    in-flight samples of this prompt.
            per_prompt = self._prompt_workers.get(meta.prompt_id, {})
            min_cnt = min(per_prompt.get(a, 0) for a in candidates)
            spread = [a for a in candidates if per_prompt.get(a, 0) == min_cnt]
            if spread:
                candidates = spread

            # 4) Least remaining tokens (snapshot or EMA fallback).
            def score(addr: str) -> tuple[float, int]:
                return (
                    self._effective_tokens(addr, fresh),
                    self.addresses.index(addr),
                )

            return min(candidates, key=score)

    def _rr_address(self) -> str:
        return self.addresses[self._rr_cursor % len(self.addresses)]

    # -- request lifecycle ----------------------------------------------
    async def acquire_and_route(self, meta: SeerMeta, est_len: float | None = None) -> str:
        """Admission (Probe-then-LPT) followed by worker selection."""
        est = float(est_len) if est_len is not None else self.tracker.estimate(meta.prompt_id)
        if meta.max_new_tokens:
            est = min(est, float(meta.max_new_tokens))
        est = max(0.0, est)

        tag = await self.admission.acquire(
            prompt_id=meta.prompt_id,
            sample_idx=meta.sample_idx,
            turn_index=meta.turn_index,
            est_len=est,
        )
        with self._lock:
            address = self.pick_worker(meta, est)
            key = meta.trajectory_key
            if meta.turn_index == 0 or key not in self._binding:
                # turn 0 writes the trajectory binding (first write wins);
                # a trajectory first seen on turn >= 1 is bound here too.
                self._binding.setdefault(key, address)
            elif meta.is_continuation:
                # Re-bind this trajectory if its sticky worker was over the
                # KV watermark (or otherwise re-selected).
                self._binding[key] = address
            per_prompt = self._prompt_workers.setdefault(meta.prompt_id, {})
            per_prompt[address] = per_prompt.get(address, 0) + 1
            self._inflight[address] = self._inflight.get(address, 0) + 1
            self._pending_tokens[address] = self._pending_tokens.get(address, 0.0) + est
            self._dispatches += 1
            rr = self._rr_address()
            self._rr_cursor += 1
            if address != rr:
                self._remote_dispatches += 1
            if self.logger is not None:
                self.logger.debug(
                    "seer dispatch prompt=%s sample=%s turn=%s est=%.1f -> %s (%s)",
                    meta.prompt_id,
                    meta.sample_idx,
                    meta.turn_index,
                    est,
                    address,
                    tag,
                )
        return address

    def on_probe_progress(self, meta: SeerMeta, generated_tokens: float) -> float:
        """Raise the prompt's length lower bound from live probe progress."""
        return self.tracker.on_probe_progress(meta.prompt_id, generated_tokens)

    def on_complete(
        self,
        meta: SeerMeta,
        completion_tokens: float,
        *,
        address: str | None = None,
        success: bool = True,
    ) -> None:
        """Finish one request: update estimators and release the gate."""
        with self._lock:
            addr = address
            if addr is None:
                per_prompt = self._prompt_workers.get(meta.prompt_id, {})
                if per_prompt:
                    addr = max(per_prompt.items(), key=lambda kv: kv[1])[0]
            if addr is not None:
                self._inflight[addr] = max(0, self._inflight.get(addr, 0) - 1)
                est = self.tracker.estimate(meta.prompt_id)
                self._pending_tokens[addr] = max(
                    0.0, self._pending_tokens.get(addr, 0.0) - est
                )
                per_prompt = self._prompt_workers.get(meta.prompt_id)
                if per_prompt and per_prompt.get(addr, 0) > 0:
                    per_prompt[addr] -= 1
                    if per_prompt[addr] == 0:
                        per_prompt.pop(addr)
                    if not per_prompt:
                        self._prompt_workers.pop(meta.prompt_id, None)
                if success and completion_tokens > 0:
                    a = self.config.ema_alpha
                    prev = self._worker_ema.get(addr)
                    self._worker_ema[addr] = (
                        float(completion_tokens)
                        if prev is None
                        else (1.0 - a) * prev + a * float(completion_tokens)
                    )
                    self._worker_ema_samples[addr] = self._worker_ema_samples.get(addr, 0) + 1
            if success and completion_tokens > 0:
                self.tracker.on_complete(meta.prompt_id, completion_tokens)
        self.admission.release()

    # -- observability ---------------------------------------------------
    def stats(self) -> dict[str, Any]:
        with self._lock:
            fresh = self._fresh_snapshots()
            worker_tokens = {
                a: round(self._effective_tokens(a, fresh), 3) for a in self.addresses
            }
            inflight = dict(self._inflight)
            dispatches = self._dispatches
            remote_ratio = (self._remote_dispatches / dispatches) if dispatches else 0.0
        values = list(worker_tokens.values())
        mean = sum(values) / len(values) if values else 0.0
        skew = (max(values) / mean) if mean > 0 else 1.0
        adm = self.admission.snapshot()
        out: dict[str, Any] = dict(
            inflight=adm["in_flight"],
            inflight_by_worker=inflight,
            worker_tokens=worker_tokens,
            tok_skew=round(skew, 4),
            queued_waits=adm["queued_waits"],
            lpt_dispatches=adm["lpt_dispatches"],
            probe_dispatches=adm["probe_dispatches"],
            bypass_dispatches=adm["bypass_dispatches"],
            direct_dispatches=adm["direct_dispatches"],
            max_queue_depth=adm["max_queue_depth"],
            dispatches=dispatches,
            remote_ratio=round(remote_ratio, 4),
            snapshots_ok=(self.monitor.polls_ok if self.monitor else 0),
            snapshots_failed=(self.monitor.polls_failed if self.monitor else 0),
            fallback_ema={
                a: round(self._worker_ema.get(a, 0.0), 2) for a in self.addresses
            },
        )
        return out

    def stats_line(self) -> str:
        """Single-line JSON for periodic route-stat logging."""
        return json.dumps(self.stats(), ensure_ascii=False, sort_keys=True)
