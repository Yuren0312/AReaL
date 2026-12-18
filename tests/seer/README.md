# SEER 离线单测与双节点复现说明

## 1. 离线单测（无 Ray / 无 GPU / 无 NPU / 无 torch / 无网络）

依赖：Python >= 3.10 + pytest（纯标准库实现，不需要安装 AReaL 依赖）。

```bash
cd AReaL
pytest -q tests/seer/test_seer_router.py
# 期望：24 passed in ~1.5s
```

覆盖点：配置校验与 `max_running_per_worker` 自动推导；metadata 提取；EMA 与探针下界；
`get_scheduler_load` 解析别名/百分比归一化；监控线程新鲜度/过期/超时/失败静默回退；
Probe-first + LPT 队列顺序与不插队；`turn_index>=1` 满闸口 bypass 不死锁；同题跨 DP 打散；
KV 高水位避让与全超水位退化；剩余 Token 最少选卡；无快照 EMA 回退；Session 粘性 + 超水位重绑定；
端到端 Probe-then-LPT 流程与 `tok_skew / queued_waits / lpt_dispatches / remote_ratio` 统计。

## 2. 双节点 A3（2 × 16 卡 NPU）复现步骤（待有算力后执行）

```bash
source <CANN>/bin/setenv.bash
conda activate <训练环境>
cd AReaL && pip install -e . && pip install pytest

# 2.1 离线单测（任意节点）
pytest -q tests/seer/test_seer_router.py

# 2.2 拉起 Ray 集群（Head + Worker），按 AReaL 官方脚本启动
# 2.3 基线 run：复用任务配置，仅追加
#     ++inference.seer_router.enable=false
# 2.4 SEER run：只改
#     ++inference.seer_router.enable=true ++inference.seer_router.probe_k=2
#     （其余模型 checkpoint / 数据集顺序 / 并行切分 / 推理并发上限 / 采样参数保持完全一致）
#     max_running_requests 未显式设置时由配置自动推导；如需显式覆盖：
#     ++inference.seer_router.max_running_per_worker=<N>
# 2.5 至少 1 个完整 Epoch 或 >= 50 步；保存配置文件、启动命令、commit id、训练日志与路由统计日志
```

### Worker 侧 `get_scheduler_load` 端点约定

SEER 后台监控对每个推理 worker 发 `GET http://<addr>/get_scheduler_load`，期望 JSON：

```json
{"running_output_tokens": 12345, "kv_cache_usage": 0.42, "running_requests": 8}
```

- 字段别名兼容：`inflight_output_tokens` / `num_running_output_tokens`、`kv_cache_utilization` / `kv_cache_usage_perc`（>1 按百分比处理）、`num_running_reqs` / `running` / `inflight_requests`。
- 端点缺失或超时（默认 0.25s）→ 该 worker 自动回退到 EMA 估算（`fallback_ema` 字段），不报错、不阻塞派发。
- 复现时如 vLLM-Ascend 分支尚未挂该只读端点，SEER 仍可按 EMA 回退运行；完整实验建议挂上该端点以验证「在途 `running_output_tokens` + KV 水位避让」两项。

### 需要记录的对比指标

| 指标 | 基线（enable=false） | SEER（enable=true, probe_k=2） | 目标 |
|---|---|---|---|
| `time/rollout_s` |  |  | Rollout 吞吐 ≥ +12% |
| `time/iteration_s`（E2E） |  |  | ≥ +10% |
| `worker_tokens` / `tok_skew` |  |  | `tok_skew ≤ 1.05×` |
| `remote_ratio` |  |  | 观测项 |
| `rollout/reward/mean` |  |  | 无退化 |
| `train/grad_norm` / `staleness` |  |  | 0-staleness |

路由统计日志：`SeerRouter.stats_line()` 输出单行 JSON（`inflight / worker_tokens / tok_skew / queued_waits / lpt_dispatches / probe_dispatches / bypass_dispatches / remote_ratio / snapshots_ok / snapshots_failed / fallback_ema`），建议每个 `stats_log_interval_s`（默认 10s）落一行到 `seer_route_stats.jsonl`。
