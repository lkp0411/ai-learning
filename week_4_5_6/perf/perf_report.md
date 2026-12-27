# perf_report — Week 7 性能测试记录

> 日期：2026-12-27（Day 3 收尾）
> 环境：Windows + RTX 5060 Laptop 8GB，Qwen2.5-3B-Instruct GGUF Q4_K_M（2.0 GiB），llama-server b13435 / commit 0c93da0d7，`-ngl 99`，`-c 16384 -np 4`，alias `qwen2.5-3b-q4`。
> 相关文件：`prompt_matrix.py`、`prompts.jsonl`、`prompt_matrix.json`、`make_prompts.py`、`kv_cache_calc.py`、`baseline.json`。

## 1. KV cache 公式与 nvidia-smi 实测对照

**公式**（Qwen2.5-3B-Instruct：36 层、2 个 KV head、head_dim 128、fp16）：

```
每 token KV = 2(K/V) × 36 层 × 2 KV head × 128 head_dim × 2 字节 = 36,864 B = 36 KB
每槽 KV    = 单槽最大 token 数 × 36 KB
总 KV      = 每槽 KV × --parallel
```

| 启动参数 | 单槽 token | 每槽 KV | KV 总量 | GPU 总显存（nvidia-smi） | 减去桌面基线后的进程占用 |
|---|---|---|---|---|---|
| `-c 4096 -np 4` | 1024 | 36 MiB | **144 MiB** | 3499 MiB | 2163 MiB |
| `-c 16384 -np 4` | 4096 | 144 MiB | **576 MiB** | 3936 MiB | 2600 MiB |

- 桌面基线：1336 MiB（启动服务前）。
- 两次配置的**差值**：实测 **436 MiB**（3499→3936 的原始差为 437 MiB；按各自基线扣除为 436 MiB），公式预测 **432 MiB**（3 个额外槽长度 × 4 槽 × 1024 token × 36 KB），误差 **4 MiB（约 0.9%）**，在 nvidia-smi 的读数抖动（±40 MiB，桌面进程波动）之内 → **公式验证通过**。
- 另一次 `-c 4096 -np 4` 复测：总计 3510 MiB（基线 1296 MiB）；与 3936 MiB 的原始差 426 MiB，同样接近 432 MiB。
- 注意：`-c 16384 -np 4` 的 16384 是 4 个槽共享的总上下文，每槽 4096。RAG 默认配置就是这个（每槽放得下 ~2000 token 的 prompt + 输出）。

## 2. prompt 长度矩阵（4 档 × 4 并发）

**方法**：`prompt_matrix.py`。每个档位用 `prompts.jsonl` 里对应长度的 prompt（`make_prompts.py` 用 Qwen3B 分词器精确拼到目标长度），每档先发 1 次 warmup，然后每个并发档跑 10 个请求（`asyncio.gather` 并发），每个请求用 `_tag()` 加随机前缀避免 prefix cache 命中。`max_tokens=128`、`temperature=0.1`。TTFT 含排队 + prefill，吞吐 = 总生成 token / 墙钟时间。

**实际 prompt token**（含随机前缀约 8–10 token）：short 69 / medium 829 / long 2029 / xlong 3529（不加前缀的生成目标为 40/800/2000/3500）。

### 2.1 吞吐（tok/s）与失败数

| 档位（prompt token） | 并发 1 | 并发 2 | 并发 4 | 并发 8 | failed |
|---|---|---|---|---|---|

| short | 69 | 116.1 | 209.2 | 203.3 | 272.0 | 0 |
| medium | 829 | 104.4 | 81.1 | 214.1 | 165.4 | 0 |
| long | 2029 | 84.4 | 73.2 | 151.7 | 152.1 | 0 |
| xlong | 3529 | 60.6 | 67.7 | 82.4 | 91.1 | 0 |


### 2.2 TTFT 与端到端总延迟（ms）

| 档位 | 并发 | TTFT P50 | TTFT P95 | total P50 | total P95 | 吞吐 tok/s | failed |
|---|---|---|---|---|---|---|---|

| short | 1 | 31 | 33 | 886 | 1133 | 116.1 | 0 |
| short | 2 | 44 | 55 | 809 | 1144 | 209.2 | 0 |
| short | 4 | 73 | 88 | 1039 | 2176 | 203.3 | 0 |
| short | 8 | 66 | 1190 | 1104 | 2269 | 272.0 | 0 |
| medium | 1 | 162 | 183 | 1207 | 1230 | 104.4 | 0 |
| medium | 2 | 318 | 327 | 3125 | 3206 | 81.1 | 0 |
| medium | 4 | 414 | 663 | 2024 | 2257 | 214.1 | 0 |
| medium | 8 | 651 | 2744 | 3275 | 4137 | 165.4 | 0 |
| long | 1 | 388 | 398 | 1499 | 1552 | 84.4 | 0 |
| long | 2 | 428 | 813 | 3485 | 3535 | 73.2 | 0 |
| long | 4 | 837 | 1661 | 3108 | 3156 | 151.7 | 0 |
| long | 8 | 1272 | 4743 | 3917 | 6251 | 152.1 | 0 |
| xlong | 1 | 711 | 735 | 1554 | 1931 | 60.6 | 0 |
| xlong | 2 | 876 | 1495 | 2800 | 3568 | 67.7 | 0 |
| xlong | 4 | 1745 | 3023 | 3978 | 4817 | 82.4 | 0 |
| xlong | 8 | 2566 | 7491 | 5956 | 8941 | 91.1 | 0 |


**并发 8 时 TTFT P95 是 P50 的 10–30 倍，因为 -np 4 只有 4 个 slot，后 4 个请求排队；xlong 并发 8 的 P95 达 7.49s，说明长 prompt + 高并发是 8GB 卡的敏感点。**（本轮实测倍数：short 18.0×、medium 4.2×、long 3.7×、xlong 2.9×；题面模板中的“10–30 倍”只在 short 档成立，其余档为 3–4 倍，原因是短 prompt 单次处理很快，排队几秒相对基线被放大得更多。）

### 2.3 读表结论

1. **prompt 长度直接决定 TTFT**：并发 1 时 TTFT P50 从 short 的 31ms 涨到 xlong 的 711ms（约 23 倍），prefill 是主因；吞吐从 116.1 掉到 60.6 tok/s。
2. **4 个 slot 的拐点在并发 4→8**：并发 8 时第 5–8 个请求排队，TTFT P95 显著抬升（short 88→1190ms、medium 663→2744ms、long 1661→4743ms、xlong 3023→7491ms），总延迟 P95 同步恶化（xlong 4.82s→8.94s）。
3. **长 prompt + 高并发是 8GB 卡的敏感点**：xlong 并发 8 的 TTFT P95 7.49s、total P95 8.94s，吞吐仅 91.1 tok/s；生产上应限制并发（≤4）或缩短拼接上下文。
4. 所有 160 个请求 `failed=0`，无 400/超时。

## 3. 已知口径

- 本报告的 short 档（69 token）与 Day6 参数扫描的短 prompt（~20 token）不同口径，不能直接对比吞吐绝对值；本报告所有档位都固定 `-c 16384 -np 4`。
- TTFT/total 的 P50/P95 由 `benchmark.summarize()` 的线性插值分位数给出；n=10 时 P95 与 max 很接近，仅 4 档×4 并发、每档 10 请求的小样本。
