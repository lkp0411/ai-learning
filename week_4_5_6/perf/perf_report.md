# 推理性能分析报告（Week 7）

> 日期：2026-12-29
> 说明：本报告所有数字均来自 `perf/` 与根目录下的 JSON 文件（见 §1 数据文件索引）；若与旧文档有出入，以本报告和 JSON 为准（Week 6 的旧口径见 §8 修正清单）。

## 1. 测试方法与口径

- **硬件**：RTX 5060 Laptop 8GB，Windows 11，驱动 592.19，CUDA 13.5
- **模型**：Qwen2.5-3B-Instruct GGUF Q4_K_M（2.0 GiB，主）、Q8_0（对照，3.2 GiB）
- **框架**：llama.cpp b13435（`deploy/llama/`，commit 0c93da0d7）；RAG 应用层：Python 3.11 + FastAPI
- **服务配置**：
  - 基线 / prompt 矩阵 / 混合负载 / 应用层：`-c 16384 -np 4`（4 槽，每槽 4096 token），`-ngl 99`，alias `qwen2.5-3b-q4`
  - 短 prompt 基线（baseline.json）：`-c 4096 -np 4`（与 `perf/README.md` 一致；`-np 8` 的对比见 §6）
  - 参数扫描里的短 prompt 组（§6 引自 `records/week_4_5_6/bench_result.md` §7）：`-c 4096 -np 4/8`、`-c 8192 -np 4` 等
- **分位数算法**：nearest-rank（`ceil(q·n)` 取第 `rank` 小）；已修复 Week 6 的 `sorted[int(0.95n)]` 在 n=10/20 时取到最大值的问题。`meta.quantile_method == "nearest-rank"` 可在 baseline.json / prompt_matrix.json / mixed_load.json 中核对。
- **warmup**：每档并发前 3 次丢弃（benchmark/mixed_load；`bench_e2e.py` 在整轮开头 warmup 1 次；prompt_matrix 每档 1 次）
- **prompt cache**：每个请求前加随机前缀 `编号XXXX：` 禁用 LCP 前缀缓存（`prompt_cache_disabled_by: "random prefix"`）
- **请求规模**：基线每档 20 请求；prompt 矩阵每档 10 请求；混合负载每档 100 请求；`max_tokens=128`、`temperature=0.1`（混合负载 `temperature=0.1`）
- **波动**：同一配置跨天/跨轮 ±10–20%（GPU 频率、温控、后台进程）；**组内同轮相对差异比跨轮绝对值可信**
- **数据文件索引**：

| 文件 | 内容 | 正文引用 |
|---|---|---|
| `perf/baseline.json` | 基线（并发 1/2/4/8，各 20 请求，nearest-rank，warmup 3，随机前缀） | §2 |
| `perf/prompt_matrix.json` | 4 档 prompt × 4 并发（含 prompts.jsonl） | §3 |
| `perf/kv_cache_calc.py` | KV cache 公式输出（36 层/2 KV head/128 head_dim） | §4 |
| `perf/opt_*.json` + `opt_suite_meta.json` | 长上下文优化项复测（flash-attn / batch / ctx32k / KV 量化） | §4、§6 |
| `perf/quality_rag30.md` + `eval_q4_rag30.csv` / `eval_q8_rag30.csv` | Q4 vs Q8 的 RAG 30 题同口径 | §5 |
| `perf/profile_rag.json` | RAG 分段耗时（10 题） | §7 |
| `perf/load_test_before.json` / `load_test_after.json` | FastAPI 异步阻塞修复前后并发压测 | §7 |
| `e2e_latency.json` | 端到端延迟（`deploy/bench_e2e.py`，10 题含 rerank） | §7 |
| `perf/mixed_load.json` | 混合负载 100 请求，并发 4/8 | §6 |
| `perf/spec_test.py` / `spec_baseline.json` / `spec_draft.json` | 投机解码（0.5B draft）对照 | §6 |
| `records/week_4_5_6/bench_result.md` §7 | 参数扫描 A–F（短 prompt，重测版） | §6 |

## 2. 基线结果（perf/baseline.json）

Q4_K_M、`-c 4096 -np 4`、每档 20 请求、warmup 3、随机前缀。来源：`perf/baseline.json`。

| 并发 | n | TTFT P50 | TTFT P95 | TTFT P99 | total P50 | total P95 | total P99 | 吞吐 (tok/s) | failed |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 20 | 29 ms | 32.2 ms | 46.8 ms | 1.00 s | 1.07 s | 1.07 s | 98.9 | 0 |
| 2 | 20 | 55.8 ms | 58.2 ms | 58.7 ms | 1.13 s | 1.16 s | 1.16 s | 148.7 | 0 |
| 4 | 20 | 94.3 ms | 109.4 ms | 110.6 ms | 1.37 s | 2.57 s | 2.57 s | 173.7 | 0 |
| 8 | 20 | 112.0 ms | 1539.2 ms | 1600.7 ms | 1.56 s | 3.32 s | 3.49 s | 189.6 | 0 |

**结论**：

- TTFT P50 从并发 1 的 29 ms 涨到并发 8 的 112 ms；并发 8 的 TTFT P95 跳变到 **1.54 s**（只有 4 个 slot，后 4 个请求排队）。
- 吞吐 98.9 → 148.7 → 173.7 → 189.6 tok/s，**并发 4 之后基本饱和**（4→8 只 +9%）。
- **P95 ≠ max**：nearest-rank 下 n=20 的 P95 取第 19 个值（如 c1 1.0718 < max 1.0746；c2 1.1632 < 1.1633；c4 2.5667 < 2.5682；c8 3.3182 < 3.4877），修复生效。
- 该轮同时对所有并发档记录了随机前缀（`prompt_cache_disabled_by`），不是 Week 6 的缓存命中数据。

## 3. Prompt 长度 × 并发矩阵（perf/prompt_matrix.json）

**方法**：`perf/prompt_matrix.py`。prompt 来自 `perf/prompts.jsonl`（`perf/make_prompts.py` 用 Qwen3B 分词器精确拼到目标长度，且用真实句式避免重复触发缓存）；每档 warmup 1 次，每并发档 10 请求，`max_tokens=128`、`temperature=0.1`，随机 tag 前缀禁缓存。服务固定 `-c 16384 -np 4`。

**实际 prompt token**（不含约 8 token 随机前缀）：short 69 / medium 829 / long 2029 / xlong 3529（生成目标 40 / 800 / 2000 / 3500）。

### 3.1 吞吐（tok/s）

| 档位（prompt token） | 并发 1 | 并发 2 | 并发 4 | 并发 8 | failed |
|---|---|---|---|---|---|
| short (69) | 116.1 | 209.2 | 203.3 | 272.0 | 0 |
| medium (829) | 104.4 | 81.1 | 214.1 | 165.4 | 0 |
| long (2029) | 84.4 | 73.2 | 151.7 | 152.1 | 0 |
| xlong (3529) | 60.6 | 67.7 | 82.4 | 91.1 | 0 |

### 3.2 TTFT 与端到端延迟（ms）

| 档位 | 并发 | TTFT P50 | TTFT P95 | total P50 | total P95 | 吞吐 tok/s | failed |
|---|---|---|---|---|---|---|---|
| short | 1 | 30.5 | 32.8 | 886 | 1132.6 | 116.1 | 0 |
| short | 2 | 44.1 | 54.7 | 809 | 1144.1 | 209.2 | 0 |
| short | 4 | 73.5 | 88.1 | 1039 | 2176.1 | 203.3 | 0 |
| short | 8 | 66.2 | 1190.2 | 1104 | 2268.7 | 272.0 | 0 |
| medium | 1 | 161.8 | 183.4 | 1207 | 1229.8 | 104.4 | 0 |
| medium | 2 | 318.3 | 326.6 | 3125 | 3205.6 | 81.1 | 0 |
| medium | 4 | 413.8 | 662.7 | 2024 | 2257.2 | 214.1 | 0 |
| medium | 8 | 650.7 | 2744.2 | 3275 | 4137.4 | 165.4 | 0 |
| long | 1 | 387.6 | 398.2 | 1499 | 1551.9 | 84.4 | 0 |
| long | 2 | 428.1 | 812.5 | 3485 | 3535.4 | 73.2 | 0 |
| long | 4 | 836.7 | 1660.8 | 3108 | 3156.2 | 151.7 | 0 |
| long | 8 | 1271.7 | 4743.1 | 3917 | 6251.1 | 152.1 | 0 |
| xlong | 1 | 711.1 | 735.3 | 1554 | 1930.7 | 60.6 | 0 |
| xlong | 2 | 876.1 | 1495.2 | 2800 | 3567.8 | 67.7 | 0 |
| xlong | 4 | 1745.1 | 3023.3 | 3978 | 4816.9 | 82.4 | 0 |
| xlong | 8 | 2565.8 | 7491.5 | 5956 | 8940.7 | 91.1 | 0 |

### 3.3 结论

1. **TTFT 随 prompt 长度近似线性**：并发 1 时 TTFT P50 从 short 30.5 ms 到 xlong 711.1 ms；斜率约 **0.20 ms/token**（prefill ~5k tok/s）。
2. **并发 4→8 的拐点是 4 个 slot**：并发 8 时第 5–8 个请求排队，TTFT P95 相对 P50 的倍数：short 18.0×、medium 4.2×、long 3.7×、xlong 2.9×（短 prompt 单次处理快，排队相对基线被放大得更多）。
3. **xlong 3529 token 并发 8 的 TTFT P95 = 7.49 s、total P95 = 8.94 s**，是 8GB 卡的敏感点：生产上应限制并发（≤4）或缩短拼接上下文。
4. **上下文墙**：每槽可用 = `-c / -np`，必须 ≥ prompt + max_tokens；`-c 4096 -np 8` 每槽只有 512，只能跑短 prompt；RAG 的约 2100 token prompt 需要 `-c 16384 -np 4`（每槽 4096）。
5. 全部 160 个请求 **failed = 0**（无 400 / 超时 / OOM）。

## 4. KV Cache 账本

**公式**（Qwen2.5-3B-Instruct：36 层，2 个 KV head，head_dim 128，hidden 2048）：

```
每 token KV = 2(K/V) × 36 层 × 2 KV head × 128 head_dim × 2 字节 = 36,864 B = 36 KB（fp16）
每槽 KV     = 单槽 token 数 × 每 token KV
总 KV       = 每槽 KV × -np
```

**实测对照**（nvidia-smi，桌面基线 1296–1336 MiB 随桌面进程波动）：

| 启动参数 | 单槽 token | 每槽 KV | KV 总量（fp16） | nvidia-smi 总显存 | 扣桌面基线 | 说明 |
|---|---|---|---|---|---|---|
| `-c 4096 -np 4` | 1024 | 36 MiB | 144 MiB | 3499 MiB | 2163 MiB | baseline 用 |
| `-c 16384 -np 4` | 4096 | 144 MiB | 576 MiB | 3936 MiB | 2600 MiB | 主配置 |
| `-c 32768 -np 4` | 8192 | 288 MiB | 1152 MiB | 3180 MiB* | +580 MiB* | opt_ctx32k（相对 2600） |
| `-c 16384 -np 4 -ctk q8_0 -ctv q8_0` | 4096 | 72 MiB | 288 MiB | 2338 MiB* | −262 MiB* | opt_kv_q8_0 |
| `-c 16384 -np 4 -ctk q4_0 -ctv q4_0` | 4096 | 36 MiB | 144 MiB | 2194 MiB* | −406 MiB* | opt_kv_q4_0 |

\* 这三行来自 `perf/opt_suite_meta.json`（同一天复测，基线 2600 MiB）；前两行来自 `perf/README.md` / 本报告 §1。

**核对**：`-c 4096 -np 4` → `-c 16384 -np 4` 实测差 **436 MiB**（3499→3936，扣各自基线 2163→2600 为 437；另一次 4096 复测 3510/基线 1296，差 426），公式预测 **432 MiB**（3 个额外 1024 token × 4 槽 × 36 KB = 432 MiB），误差约 0.9%，在 nvidia-smi ±40 MiB 抖动内 → **公式验证通过**。

- 数据来源：`perf/kv_cache_calc.py` 输出、`perf/opt_suite_meta.json`、`perf/README.md`。
- 注意：`-c` 是**总**上下文，每槽 = `-c / -np`；`-c 4096 -np 8` 每槽 512。

## 5. 量化对比（quality_rag30.md 摘要）

同口径 RAG 30 题（单段 10 / 跨段 10 / 无答案 10），`RAG_BACKEND=http`，llama-server `-c 16384 -np 4`，alias 分别 `qwen2.5-3b-q4` / `qwen2.5-3b-q8`，其余相同。来源：`perf/quality_rag30.md`、`eval_q4_rag30.csv`、`eval_q8_rag30.csv`。

| 指标 | Q4_K_M | Q8_0 |
|---|---|---|
| 无答案题拒答率 | 10/10 | 10/10 |
| 可验证率（20 可答） | 16/20（80%） | 18/20（90%） |
| JSON 校验通过 | 17/20 | 19/20 |
| 数字幻觉拦截（ungrounded） | 3（#4、#5、#19） | 1（#4） |
| 30 题总耗时 | 17 s | 19 s（+12%） |
| 显存（nvidia-smi） | 3893 MiB | 5185 MiB（+1292） |
| 闭卷 10 题事实错误（`quality_check`） | 约 3 处 | 约 3 处（方向不同） |
| 短 prompt 吞吐（Week 6 同机对比） | 约 1.4× | 1.0× |

**结论**：

- 拒答率 **10/10 vs 10/10**：拒答主要靠工程约束（Prompt + 代码拦截 + 阈值），不依赖量化精度。
- Q8 的可验证率略高（90% vs 80%）、数字幻觉更少（1 vs 3），方向一致但样本小（n=20 可答），不做强结论。
- 耗时 +12%、显存 +1.3 GiB；**8GB 卡默认选 Q4_K_M，内存宽裕/质量保守选 Q8_0**。
- 另：30 题里 gold 命中数（6/10、5/10 两档相同）因 `rag_evalset.jsonl` 的 gold 仍是旧 33 chunk 版、和当前 277 chunk 索引不匹配，**不作为有效指标**，只做流程一致性说明。

## 6. 优化项排序

| 优化项 | 场景 / 参数 | 吞吐影响 | 延迟影响 | 显存影响 | 结论 |
|---|---|---|---|---|---|
| `-np 8` | 短 prompt（-c 4096） | 并发 4：254.2→250.8（持平）；并发 8：**239.2→337.5（+41%）** | TTFT P95(8) **1701→163 ms**；total P95(8) **4.14→2.89 s** | 0（2164 MiB 不变） | **短 prompt 推荐**；长 prompt 每槽 512 不可用，RAG 仍是 -c 16384 -np 4 |
| `-c 8192`（-np 4） | 短 prompt | 无（259.1 vs 239.2） | 无 | +146 MiB（2164→2310） | 短 prompt 不推荐；长 prompt 无收益，仅每槽需更长时用 |
| `-c 32768`（-np 4） | 长 prompt | 145.7 vs 145.8 | TTFT 432 vs 426 ms | +580 MiB | 每槽 >4096 才需要 |
| `--flash-attn on` | 长 prompt | 145.3 vs 145.8 | TTFT 427 vs 426 ms | 0 | 无收益（默认 `-fa auto` 在 CUDA 已启用） |
| `-b 512 -ub 512` | 长 prompt | 140.4 vs 145.8 | TTFT 433 vs 426 ms | 0 | 无收益（默认 b=2048、ub=512） |
| KV cache `q8_0` | 长 prompt | 134.9 vs 145.8（误差内略低） | TTFT 441 vs 426 ms | **−262 MiB（−10%）** | **可保留**：质量 5/5、3/5 与基线一致 |
| KV cache `q4_0` | 长 prompt | 135.2 vs 145.8 | TTFT 438 vs 426 ms | −406 MiB | **不推荐**：RAG 5 题 4/5、可验证 1/5，闭卷退化（重复词/答非所问/年代错） |
| 混合负载并发 8 vs 4 | 40/30/20/10 混合 | 251.4→275.3（+9.5%） | TTFT P95 **0.50→1.76 s**；total P95 2.80→3.59 s | 0 | 延迟敏感用并发 4；8 只在吞吐优先时 |
| 投机解码（0.5B draft） | -md/-ngld 99 | -3.4%~+2.9%（噪声内） | — | +116 MiB | 不推荐默认开启 |
| FastAPI 异步修复（run_in_threadpool） | /query 并发 4/8 | wall 2.58→**1.25 s**（c4）、2.57→**1.14 s**（c8） | p50 c4 1.03→0.40 s | 0 | **已修**（§7） |
| 索引缓存（_INDEX_CACHE） | retrieve 每次调用 | faiss 0.07 ms | 省每次磁盘 IO | ~1 MB 常驻 | **已加**（§7） |
| rerank（bge-reranker-base） | RAG 长 prompt | — | +88 ms（占 e2e 19%） | +0.1 GB 级 | **保留**：跨段 R@1 90→100%、R@2 80→90%（Week 5 同口径） |

> 同轮 A–F 扫描（`records/week_4_5_6/bench_result.md` §7，2026-12-24 重测，`-c 4096 -np 4/8` 等）：A 基线 107.7/169.2/254.2/239.2，B（-np 8）106.8/178.7/250.8/337.5，C 110.1/176.8/261.8/259.1，D（-np 2）113.3/174.9/176.8/183.5，E 105.4/172.0/247.1/279.4，F 104.8/169.1/291.1/289.9（并发 1/2/4/8，tok/s，P95(8)：A 4.14、B 2.89、C 4.20、D 4.60、E 3.02、F 2.92 s）。该表是**短 prompt、随机前缀、每档 20 请求**；与 §2 基线同场景不同轮次（绝对值有 ±20% 波动），**两组数字不可混用**。

## 7. RAG 应用层优化（profile_rag.json + load_test.py）

### 7.1 分段耗时（perf/profile_rag.py，10 题）

环境：Q4_K_M 3B HTTP 后端（llama-server `-c 16384 -np 4`），rerank 开，top_k=5，无历史；脚本手工串起 `retrieve → _build_context → generate_text → check_groundedness`。来源：`perf/profile_rag.json`（含 10 行明细）。

| 阶段 | mean (ms) | 占 e2e | 说明 |
|---|---|---|---|
| encode | 5.4 | 1.2% | BGE-small-zh 编码 question（含 instruction 前缀） |
| faiss | 0.07 | <0.1% | 277 chunk FlatIP 搜索 |
| rerank | 88.4 | 19.2% | bge-reranker-base 对 top10 精排 |
| retrieve 合计 | 93.8 | 20.4% | encode + faiss + rerank |
| generate | 366.0 | 79.6% | 3B 生成 JSON 答案 |
| verify | 0.03 | <0.1% | 数字回查原文 |
| **e2e** | **459.9** | 100% | |

> 另一份端到端数据 `e2e_latency.json`（`deploy/bench_e2e.py`，10 题、rerank 开、经 `ask_rag`，2026-12-26 重跑）：total mean **676.9 ms**（p50 637.8 / p95 854.0 / max 854.0），其中 retrieve mean 113.5 ms、generate mean 563.3 ms（p95 743.5）；逐题 total = [483, 638, 615, 824, 605, 593, 719, 607, 854, 830] ms。与 profile_rag 的 459.9 ms 差异来自不同天 GPU 状态/取整口径（generate 占绝对大头这一点一致：profile 80%，e2e 83%）。**报告口径以 profile_rag 的分段表为准**。

**结论**：

- generate 366 ms 占 80%，是绝对大头 → 优化顺序：控制 `max_tokens`、精简 prompt / 资料条数、高频问题缓存。
- rerank 88 ms（19%）换首位命中 90%→100%，性价比高，保留。
- encode/faiss/verify 可忽略。

### 7.2 FastAPI 异步阻塞修复 + before/after

修复：`app/main.py` 的 `async def query_rag` 里原来同步调用 `ask_rag(...)`，会阻塞 uvicorn 事件循环；改为 `await run_in_threadpool(ask_rag, query=..., top_k=..., use_rerank=..., history=...)`。

验证：`perf/load_test.py` 打 `http://127.0.0.1:8000/query`，每档 8 个请求（外加 1 次 warmup，wall 含 warmup），Q4 HTTP 后端，rerank 关，top_k=5。来源：`perf/load_test_before.json`、`perf/load_test_after.json`。

| 并发 | before wall | before p50 | before p95 | after wall | after p50 | after p95 |
|---|---|---|---|---|---|---|
| 1 | 2.90 s | 0.27 s | 0.37 s | 2.84 s | 0.26 s | 0.38 s |
| 2 | 2.53 s | 0.43 s | 0.62 s | 2.03 s | 0.32 s | 0.75 s |
| 4 | 2.58 s | 1.03 s | 1.17 s | **1.25 s** | **0.40 s** | 0.51 s |
| 8 | 2.57 s | 1.24 s | 2.30 s | **1.14 s** | **0.63 s** | **0.88 s** |

- 并发 4：wall 2.58 → 1.25 s（约 2.1×），p50 1.03 → 0.40 s。
- 并发 8：wall 2.57 → 1.14 s，p50 1.24 → 0.63 s；受 llama-server 4 槽限制，第 5–8 个排队，p95 0.88 s（仍好于 before 的 2.30 s）。
- 并发 1 两版无差别（2.90 vs 2.84，噪声）。

### 7.3 索引缓存（retrieve.py）

- 缓存前：每次 `retrieve()` 都 `load_index()` 读盘（`index/faiss.index` + `metadata.jsonl`）。
- 缓存后：模块级 `_INDEX_CACHE`（按 `index_dir` 为 key），进程内只读一次；`load_index()` 保留，只在 `_get_index()` 里包缓存。
- 效果：FAISS 搜索本身 0.07 ms，索引计算不是瓶颈；省的是每次调用的磁盘 IO。代价：索引常驻内存（约 1 MB 级），切换 index 目录需换 key。

## 8. Week 6 数据修正清单

| 项 | 旧（Week 6） | 新（Week 7） | 证据 |
|---|---|---|---|
| P95 算法 | `sorted[int(0.95n)]`，n=10/20 时取到最大值 | nearest-rank（`ceil(q·n)` 第 rank 小），并记录 p99/max | `perf/benchmark.py`、baseline meta |
| 短 prompt 吞吐 | 115/296/304（缓存命中） | **98.9/148.7/173.7/189.6**（随机前缀，无缓存，-c 4096 -np 4，20 请求/档） | `perf/baseline.json` |
| 短 prompt 扫描 | 111/181/237/231 → 4.21 s | 重测 A–F：B（-np 8）239→338 tok/s，P95 4.14→2.89 s | `bench_result.md` §7 |
| e2e_latency.json | 与报告不一致；第 2 题 7.7 s | 2026-12-26 重跑：mean 676.9 ms，#2 = 638 ms | `e2e_latency.json` |
| Q4/Q8 质量 | 只有闭卷 10 题 | 补 30 题同口径 RAG：可验证 80% vs 90%，幻觉 3 vs 1 | `perf/quality_rag30.md` |
| deploy README | `-c 4096` 被当成长 prompt 命令 | `-c 16384 -np 4` 用于 RAG；短 prompt `-c 4096 -np 8`；alias 统一 `qwen2.5-3b-q4` | `records/week_4_5_6/deploy/README.md` |
| FastAPI | 同步阻塞事件循环 | `run_in_threadpool`，c4 wall 2.58→1.25 s | §7.2 |
| retrieve 索引 | 每次读盘 | `_INDEX_CACHE` | §7.3 |
| resume/interview | 混用 115/296 与 380/35 | 用 Week 7 baseline 数字；chunk 数 **277 / 22 篇** | `job/resume.md`、`job/interview.md` |
| prompt cache | 未禁用，前后台请求互相命中 | 请求加随机前缀（`meta.prompt_cache_disabled_by`） | baseline.json meta |

## 9. 局限与下一步

- 单机单卡（RTX 5060 Laptop 8GB）+ Windows，未测多卡/分布式；显存/频率受笔记本温控影响，跨天 ±10–20%。
- 样本小：baseline 每档 20 请求、矩阵/混合各 10/100 请求；n=20 的 nearest-rank P95 只取 19 个中的第 19 个，P99 = max，不能当严格 SLO 分位数。
- 未测 32K 长上下文的稳定性（仅测了 `-c 32768` 的启动与短/中 prompt 延迟）。
- 投机解码只试了 0.5B Q4 draft，未记录 acceptance rate，未调 `--spec-draft-n-max`；当前结论是“不优先”。
- 未在 Linux + 更大显存上实测 vLLM；`--flash-attn`/`-b -ub` 结论仅限本机本版本 llama.cpp。
- 量化质量研究样本小（30 RAG 题 + 闭卷 10 题）；抓出的 3 个数字幻觉（700万、十七%、珠峰）说明工程校验仍必要。
- 下一步：vLLM（换 Linux/更大显存时）、长上下文开启 KV q8_0、RAG rerank 可选化、prompt 精简与高频问答缓存。
