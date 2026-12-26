# Baseline（2026-12-26）

- 配置：Qwen2.5-3B-Instruct Q4_K_M，llama-server `-c 4096 -np 4 -ngl 99`，alias `qwen2.5-3b-q4`
- 脚本：`perf/benchmark.py`（`python perf/benchmark.py`，输出 `perf/baseline.json`）
- P95 用 nearest-rank；并发 1/2/4/8 各 20 请求、每档 warmup 3 次
- 加了随机前缀（`"编号XXXX："`），禁用 LCP 缓存
- 本轮（无缓存）：并发 1/2/4/8 = 98.9 / 148.7 / 173.7 / 189.6 tok/s；total P95 = 1.07 / 1.16 / 2.57 / 3.32 s
- 并发 1 的 TTFT P50 = 29 ms（warmup 生效，不是 500 ms+）
- 并发 8 的 TTFT P95 = 1.54 s，是因为只有 4 个 slot，后 4 个请求排队
- 第 6 周的 304.4 tok/s 是缓存命中场景，本轮 189.6 是真实无缓存场景

验收（对应 `perf/baseline.json`）：

| 检查 | 结果 |
|---|---|
| `meta.quantile_method == "nearest-rank"` | ✅ |
| 并发 1/2/4/8 的 `total_p95 < total_max` | ✅（1.072<1.075、1.1632<1.1633、2.567<2.568、3.318<3.488） |
| `failed == 0` | ✅（四档都是 0） |
| warmup 3 次生效 | ✅（并发 1 TTFT P50 29 ms） |
