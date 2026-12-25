# RollPacker examples

RollPacker reduces long-tail rollout stalls in synchronous RL rounds by
speculating on extra prompts and extra candidates per prompt, then cancelling
the surplus through a bounded cancellation fence.

## Configuration (`rollpacker`)

| key | type | default | meaning |
|---|---|---|---|
| `enable` | bool | `false` | Use `prepare_packed_batch` for rollout batch preparation and switch `RLVRWorkflow` / `MultiTurnWorkflow` to their packed variants. |
| `extra_prompts` | int | `0` | Prompts admitted per round beyond the batch size (`batch_size + extra_prompts` submitted concurrently; the first `batch_size` completed groups win, surplus prompts are returned to the front of the prompt stream). |
| `extra_samples` | int | `0` | Candidates raced per prompt inside `PackedRLVRWorkflow` / `PackedAgenticWorkflow` (`group_size + extra_samples` concurrent candidates; the first `group_size` valid trajectories win). |

`enable: true` with `extra_prompts: 0` and `extra_samples: 0` reduces to the
standard round-robin batch behaviour.

## How to run

Use `examples/rollpacker/gsm8k_grpo_rollpacker.yaml` as the base config, then
run the standard math entry point:

```bash
python3 examples/math/gsm8k_rl.py --config examples/rollpacker/gsm8k_grpo_rollpacker.yaml
```

Make sure the rollout backend is the single-process WorkflowExecutor /
RemoteInfEngine path (the distributed `RolloutController` RPC path raises
`NotImplementedError` for `prepare_packed_batch` in this version).

## What is wired

* `areal/infra/rollpacker/`: `RollPackerConfig`, `PromptStream` /
  `ResumablePromptStream` / `StatefulPromptSource`, `PackedGroupRunner` +
  `SessionFence`, `PackedRoundScheduler` + `sample_packed_round`.
* `areal/api/cli_args.py`: `PPOConfig.rollpacker` (inherited by `GRPOConfig`).
* `areal/workflow/rlvr.py`: `PackedRLVRWorkflow` (finite-reward + policy
  version validation, `rollout_group` with per-trajectory rewards).
* `areal/workflow/multi_turn.py`: `PackedAgenticWorkflow` (multi-turn
  agentic racing).
* `areal/infra/async_task_runner.py` / `workflow_executor.py`: per-task
  cancellation (`cancel_task`) with staleness slot release
  (`StalenessManager.on_rollout_cancelled`).
* `areal/infra/remote_inf_engine.py` / `controller/train_controller.py`:
  `prepare_packed_batch`, `cancel_task`.
* `areal/trainer/rl_trainer.py`: `_apply_rollpacker_workflow` +
  `rollpacker.enable` switch in the training loop.

## Metrics

Packed workflows log `rollpacker_cancelled`, `rollpacker_invalid`,
`rollpacker_quiesced` and `rollpacker_cleanup_s` through `stats_tracker`.

## Tests

```bash
pytest tests/infra/test_rollpacker.py -q
```

## Known limitations

* Distributed `RolloutController` RPC path is not supported yet (see above).
* Prompt-stream `state_dict` / `load_state_dict` are exposed on
  `ResumablePromptStream`, but are not yet wired into `recover_handler`;
  on checkpoint recovery, deferred (extra) prompts may be re-read from the
  dataloader.
* `reward_normalization` continues to be applied downstream from
  `rollout_group` rewards, matching the non-packed tensor-dict path.