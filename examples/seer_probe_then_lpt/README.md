# SEER: Probe-then-LPT online length-aware scheduling plugin

SEER reorders **when** and **where** requests of the same rollout step are dispatched
inside `RemoteInfEngine` (it never changes sampling semantics, never drops/defers/truncates
a sample, and keeps strict 0-staleness). With `inference.seer_router.enable=false` (default)
AReaL behaves exactly as before with zero extra threads and zero polling.

## What it does

1. **Probe-first admission** - admits `probe_k` samples per prompt first to observe real generation length.
2. **LPT (longest-processing-time-first) admission** - queues the rest and dispatches the longest
   estimated prompt first; in-flight probe progress raises the per-prompt length floor.
3. **Cross-DP spreading** - samples of the same prompt are spread over workers instead of piling on one DP.
4. **Load-aware worker pick** - session stickiness (multi-turn) -> KV high-watermark avoidance ->
   same-prompt spread -> fewest remaining output tokens (background `/get_scheduler_load` snapshot,
   short-timeout, silent EMA fallback).
5. **Turn bypass** - `turn_index >= 1` requests bypass the gate to avoid multi-turn deadlocks.

## Files

| File | Change |
|---|---|
| `areal/infra/seer_router.py` (new) | `SeerRouter`, `AdmissionController`, `LengthTracker`, `LoadMonitor`, `pick_worker`, stats |
| `areal/api/cli_args.py` | `SeerRouterConfig` + `InferenceEngineConfig.seer_router` |
| `areal/infra/remote_inf_engine.py` | `_init_seer_router`, `choose_server(meta)`, `_seer_agenerate`, `destroy` hook |
| `areal/workflow/multi_turn.py` | adds `prompt_id / sample_idx / turn_index` metadata to `ModelRequest` |
| `tests/seer/test_seer_router.py` | 24 offline unit tests (no Ray / GPU / torch / network) |
| `tests/seer/README.md` | offline test + dual-node A3 experiment steps and metrics |
| `examples/seer_probe_then_lpt/seer_router_example.yaml` | example config overlay |

## Run the offline tests

```bash
pip install pytest
pytest -q tests/seer/test_seer_router.py   # expected: 24 passed
```

## Enable in a training run

Copy the `inference.seer_router` block from
`examples/seer_probe_then_lpt/seer_router_example.yaml` into your config and set
`enable: true` (baseline run: `enable: false`). Everything else (model, data, parallelism,
sampling parameters) must stay identical between the two runs.

Worker-side contract: SEER polls `GET http://<worker>/get_scheduler_load` expecting JSON
`{"running_output_tokens": int, "kv_cache_usage": float, "running_requests": int}`.
If the endpoint is absent or times out, SEER silently falls back to EMA estimates.

See `tests/seer/README.md` for the dual-node Atlas 800 A3 (2 x 16 NPU) experiment matrix.
