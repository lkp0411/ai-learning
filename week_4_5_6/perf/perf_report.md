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

---

## 4. Day 4：长上下文优化项复测（long / xlong × 并发 1/4）

**口径**：Q4_K_M、`-ngl 99`、`-np 4`、`-c 16384`（除非另测 `-c 32768`）；long=2029 token（≈真实 RAG 的 2107）、xlong=3529 token；每档 10 个请求、每请求随机前缀（禁用前缀缓存）、每档先 warmup 一次；并发 1 和 4；同一台机器同一天测（2026-12-28），**基线也在同一天重跑**。TTFT 为并发 1 的 P50（括号里 P95）；吞吐为并发 4 的 tok/s；P95 为线性插值。

### 4.1 长 prompt 优化项复测

| 配置 | 启动(s) | 显存(nvidia-smi) | long TTFT(c1) | long 吞吐(c4) | xlong TTFT(c1) | xlong 吞吐(c4) |
|---|---|---|---|---|---|---|
| 基线 `-c 16384 -np 4` | 4.28 | 2600 MiB | 426ms (457) | 145.8 | 754ms (785) | 80.3 |
| `--flash-attn on` | 4.13 | 2600 MiB | 427ms (453) | 145.3 | 763ms (784) | 71.1 |
| `-b 512 -ub 512` | 4.12 | 2600 MiB | 433ms (455) | 140.4 | 773ms (785) | 75.8 |
| `-c 32768 -np 4`（每槽 8192） | 4.20 | **3180 MiB** | 432ms (452) | 145.7 | 758ms (796) | 74.6 |
| `-ctk q8_0 -ctv q8_0` | 4.12 | **2338 MiB** | 441ms (477) | 134.9 | 783ms (792) | 64.9 |
| `-ctk q4_0 -ctv q4_0` | 4.12 | **2194 MiB** | 438ms (464) | 135.2 | 774ms (782) | 92.4 |

> 并发 4 的 xlong 吞吐抖动较大（同配置 ±10–20%，因为 10 个请求里最慢的一个决定 wall time），**看 TTFT（prefill）更稳**：6 组 TTFT 都在 425–440ms（long）/ 754–783ms（xlong），差异 <5%。

### 4.2 KV cache 量化（4 槽 × 4096 token）

| KV 精度 | 参数 | 4槽×4096 KV 理论 | nvidia-smi 实测(总) | 较 fp16 省 | long TTFT(c1) | long 吞吐(c4) | RAG 长链路 5 题（命中/可验证） | 闭卷 5 题人工看 |
|---|---|---|---|---|---|---|---|---|
| fp16 | 默认 | 576 MiB | 2600 MiB | — | 426ms | 145.8 | **5/5 / 3/5**（基准） | 基准 |
| q8_0 | `-ctk q8_0 -ctv q8_0` | 288 MiB | **2338 MiB** | **262 MiB** | 441ms | 134.9 | **5/5 / 3/5**（与基线一致） | 与基线相当（#4 仍出现“十四五”串台） |
| q4_0 | `-ctk q4_0 -ctv q4_0` | 144 MiB | **2194 MiB** | **406 MiB** | 438ms | 135.2 | **4/5 / 1/5**（#19 回答被截断、缺引用） | **明显退化**：重复词（“某个某个/技术进步的的”）、#1 答非所问、#4/#5 仍把“十五五”说成“十四五” |

> 实测省下的显存比理论少约 26 MiB（q8 262 vs 288、q4 406 vs 432），来自计算缓冲/对齐差异。
> “RAG 长链路 5 题”= `perf/kv_quality_rag.py` 走真实检索+约 2000 token prompt（#4/#12/#19 可答，#21/#26 无答案）；“闭卷 5 题”= `deploy/quality_check.py --n 5`，不检索资料，只做退化粗筛。

### 4.3 结论

1. **`--flash-attn on` 在长 prompt 下也没有提升**：TTFT 与基线一致（453 vs 457ms），吞吐 145.3 vs 145.8 tok/s。原因是 llama-server 默认 `-fa auto`，在 CUDA 上本来就已经启用 flash attention，显式 `on` 不改变执行路径。短 prompt 的旧结论（“无用”）在长 prompt 下**同样成立**。
2. **`-b 512 -ub 512` 无收益**：与基线持平（140.4 vs 145.8 tok/s）。注意默认 `-b` 是 2048、`-ub` 是 512，这一组其实把 logical batch 调小了，长 prompt prefill 没有可见变化。
3. **`-c 32768` 可用，显存 +580 MiB**，与理论 +576 MiB（4×4096×36KB）一致；速度持平。每槽从 4096→8192 token，未来 RAG 想塞更多资料（>4096 token/槽）时才需要它；8GB 卡上仍装得下（3180 MiB）。
4. **KV cache 量化：q8_0 是“省显存不伤质量”的档**：显存 2600→2338 MiB（省 262 MiB / 10%），速度在误差内；长链路 5 题与 fp16 完全一致（5/5 命中、3/5 可验证），闭卷 5 题也无明显退化。
5. **q4_0 不推荐**：显存省得更多（406 MiB），但质量明显下降——RAG 5 题只命中 4/5、可验证 1/5（#19 的回答被截断/没引用），闭卷出现重复字、答非所问、年代错。8GB 卡上省这 100 多 MiB 不值得。
6. **RAG 长 prompt 场景推荐配置**：`-c 16384 -np 4` + 可选 `-ctk q8_0 -ctv q8_0`；资料变多导致单槽超过 4096 时再升 `-c 32768`；`--flash-attn` 与 `-b/-ub` 不用折腾。

### 4.4 参数名词解释

- **TTFT（Time To First Token）**：从发出请求到收到第一个 token 的时间，主要花在 **prefill**（把整段 prompt 读进模型算 KV cache）。prompt 越长 TTFT 越大。
- **`--flash-attn`**：Flash Attention，用更快、更省显存的注意力实现加速长序列计算；主要影响 prefill/长上下文。默认 `auto` 在 CUDA 上已开。
- **`-b` / `-ub`**：逻辑 batch / 物理微批大小，决定一次并行计算多少 token；对长 prompt 的 prefill 吞吐有影响，但本机实测变化在误差内。
- **`-c` / `-np`**：总上下文大小 / 并发槽数；每槽可用上下文 = `-c / -np`。`-c 4096 -np 8` 每槽只有 512，RAG 的 2000+ token prompt 会 400。
- **KV cache 量化（`-ctk/-ctv`）**：KV cache 默认每 token 36KB（两层×36层×2 head×128×2B）；q8_0 把 K/V 各压到 8bit（每 token 18KB），q4_0 压到 4bit（9KB）。省的是显存，代价是 attention 计算精度，q4_0 在长上下文检索上会掉质量。

### 4.5 产物

- 脚本：`perf/opt_retest.py`（只跑 long/xlong × 并发 1/4）、`perf/run_opt_suite.py`（自动起停 5 组）、`perf/kv_quality_rag.py`（RAG 长链路质量抽样）
- 原始数据：`perf/opt_baseline.json`、`opt_flash.json`、`opt_batch.json`、`opt_ctx32k.json`、`opt_kv_q8_0.json`、`opt_kv_q4_0.json`、`opt_suite_meta.json`
- 质量抽样：`perf/kv_baseline_rag5.json`、`kv_q8_0_rag5.json`、`kv_q4_0_rag5.json`、`quality_check_{baseline,kv_q8_0,kv_q4_0}.jsonl`

## 5. Day 5：应用层性能剖析 + 异步修复 + 索引缓存

### 5.1 分段耗时（perf/profile_rag.py，10 题）

环境：Q4_K_M 3B HTTP 后端（llama-server `-c 16384 -np 4`），rerank 开，top_k=5，无历史。脚本手工串起 `retrieve → _build_context → generate_text → check_groundedness`，不做 rewrite（无历史时 rewrite≈0）。

| 阶段 | mean (ms) | 占 e2e | 说明 |
|---|---|---|---|
| encode | 5.4 | 1.2% | BGE-small-zh 编码 question（含 instruction 前缀） |
| faiss | 0.07 | <0.1% | 277 chunk FlatIP 搜索 |
| rerank | 88.4 | 19.2% | bge-reranker-base 对 top10 精排 |
| retrieve 合计 | 93.8 | 20.4% | encode + faiss + rerank |
| generate | 366.0 | 79.6% | 3B 生成 JSON 答案 |
| verify | 0.03 | <0.1% | 数字回查原文 |
| **e2e** | **459.9** | 100% | |

原始数据：`perf/profile_rag.json`（10 行明细 + summary）。

### 5.2 索引缓存（retrieve.py）

- 缓存前：每次 `retrieve()` 都 `load_index()` 从磁盘读 `index/faiss.index` + `metadata.jsonl`。
- 缓存后：模块级 `_INDEX_CACHE`（按 `index_dir` 为 key），进程内只读一次。
- 效果：FAISS 搜索本身只有 **0.07ms**，说明索引计算不是瓶颈，省下的是每次调用的磁盘 IO（在 retrieve_total 中不再重复出现）；同时 `load_index()` 保留原函数，缓存只包在 `_get_index()` 里。
- 代价：索引常驻内存（约 1MB 级），切换 index 目录时需换 key（或重启）。

### 5.3 FastAPI 异步阻塞修复 + before/after

修复：`app/main.py` 的 `async def query_rag` 里原来是同步 `ask_rag(...)`，会卡住 uvicorn 事件循环；改为 `await run_in_threadpool(ask_rag, query=..., top_k=..., use_rerank=..., history=...)`（等价于 `asyncio.to_thread`，Starlette 自带线程池）。

验证：`perf/load_test.py` 打 `http://127.0.0.1:8000/query`，每档 8 个请求（外加 1 次 warmup，wall 含 warmup），Q4 HTTP 后端，rerank 关，top_k=5：

| 并发 | before wall | before p50 | before p95 | after wall | after p50 | after p95 |
|---|---|---|---|---|---|---|
| 1 | 2.90s | 0.27s | 0.37s | 2.84s | 0.26s | 0.38s |
| 2 | 2.53s | 0.43s | 0.62s | 2.03s | 0.32s | 0.75s |
| 4 | 2.58s | 1.03s | 1.17s | **1.25s** | **0.40s** | 0.51s |
| 8 | 2.57s | 1.24s | 2.30s | **1.14s** | **0.63s** | **0.88s** |

- 并发 4：wall 2.58s → 1.25s（约 2.1×），单请求 p50 1.03s → 0.40s。
- 并发 8：wall 2.57s → 1.14s，p50 1.24s → 0.63s；但受 llama-server 只有 4 个槽限制，第 5–8 个请求排队，p95 0.88s（仍好于 before 的 2.30s）。
- 并发 1 两版无差别（单个请求没有可并发的对象），2.90 vs 2.84 是噪声。
- 原始数据：`perf/load_test_before.json`、`perf/load_test_after.json`。

### 5.4 三个问题

1. **每段占比**：generate 366ms（79.6%）、rerank 88ms（19.2%）、encode 5.4ms（1.2%）、faiss 0.07ms（<0.1%）、verify 0.03ms（<0.1%）。
2. **只优化一个改哪个**：generate 是绝对大头 → 控制 `max_tokens`、精简 prompt / 资料条数、高频问题缓存；rerank 用 88ms 换「跨段 R@1 90%→100%、Recall@2 80%→90%」性价比高，保留开启；faiss / verify 可忽略。
3. **FastAPI 并发阻塞修好了**：并发 4 的 wall 从 2.58s 降到 1.25s（不再 4×串行）；并发 8 仍受限 llama-server 4 槽排队，p95 0.88s。

产物：`perf/profile_rag.py` / `profile_rag.json`、`perf/load_test.py` / `load_test_before.json` / `load_test_after.json`、`perf/perf_report.md`（本节）；代码改动：`retrieve.py`（`return_timing` + 索引缓存）、`app/main.py`（`run_in_threadpool`）。

## 6. Day 6：混合负载压测 + 投机解码

### 6.1 混合负载（`perf/mixed_load.py` → `perf/mixed_load.json`）

配置：Q4_K_M，llama-server `-c 16384 -np 4 --alias qwen2.5-3b-q4`；并发 4 / 8 各 100 请求（随机顺序，按 40% short(40 tok) / 30% medium(800) / 20% long(2000) / 10% xlong(3500) 混合；每档先 warmup 3 次；随机 tag 前缀禁缓存）。

| 并发 | 请求数 | failed | wall | 吞吐 (tok/s) | TTFT P50 | TTFT P95 | TTFT P99 | total P50 | total P95 | total P99 |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 100 | 0 | 47.65s | 251.4 | 0.101s | 0.496s | 0.960s | 1.656s | 2.800s | 3.250s |
| 8 | 100 | 0 | 43.21s | 275.3 | 0.193s | 1.756s | 1.789s | 1.811s | 3.591s | 4.211s |

分档 TTFT P95（秒）：

| 并发 | short | medium | long | xlong |
|---|---|---|---|---|
| 4 | 0.203 | 0.204 | 0.157 | 1.600 |
| 8 | 1.488 | 1.755 | 1.782 | 1.843 |

- **failed = 0**：四种长度混合、并发 4/8 下都没有 400（上下文够）或 OOM。
- 并发 8 吞吐只比 4 高 9.5%（251→275），但 TTFT P95 从 0.50s 涨到 1.76s：只有 4 个槽，短/中/长请求和 xlong 互相排队；延迟敏感场景应该用 `-np 4`。
- 并发 4 时 xlong 的 TTFT P95 1.60s 明显高于其它档（3500 token prompt 需要先 prefill 完才有首 token），其余三档都在 0.16–0.20s。

### 6.2 投机解码（`perf/spec_test.py` → `spec_draft.json` / `spec_baseline.json`）

- 探测：`--help` 里投机解码参数是 `--spec-draft-model / -md`、`--spec-draft-ngl / -ngld`、`--spec-draft-n-max`（默认 3）、`--spec-draft-n-min`、`--spec-draft-p-min`；旧的 `--draft/--draft-max` 已移除。
- draft 模型：`Qwen/Qwen2.5-0.5B-Instruct-GGUF` 的 `qwen2.5-0.5b-instruct-q4_k_m.gguf`（491MB）下到 `models/gguf/`。
- 启动：`... -md models/gguf/qwen2.5-0.5b-instruct-q4_k_m.gguf -ngld 99`，其余同 `-c 16384 -np 4`。显存 3895→4011 MiB（+116 MiB）。
- 同日对照（每档 warmup 1 次 + 10 轮，随机 tag 禁缓存）：

| 测试项 | 无 draft 基线 | 挂 draft | 变化 |
|---|---|---|---|
| short，并发 1 | 112.3 tok/s | 112.6 tok/s | +0.3% |
| short，并发 4 | 263.3 tok/s | 254.3 tok/s | -3.4% |
| long，并发 1 | 76.2 tok/s | 76.4 tok/s | +0.3% |
| xlong，并发 1 | 58.1 tok/s | 59.8 tok/s | +2.9% |
| 显存 | 3895 MiB | 4011 MiB | +116 MiB |

**结论**：在当前 8GB 笔记本 + 3B Q4 + 0.5B draft 组合下，投机解码基本没有收益（-3.4%~+2.9%，在重复请求波动范围内），还多占 116MiB 显存，不建议默认开启（可能接受率低 + draft 前向本身占带宽；未单独记录 acceptance rate）。若想再试可换更大/同系列的 draft 或调 `--spec-draft-n-max`，但按目前数据不优先。
