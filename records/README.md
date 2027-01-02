# 学习记录总索引（Week 1 → Week 8）

> 这个文件夹集中存放所有**记录类文档**（周复盘、评测报告、技术笔记、论文摘要、简历/面试稿、部署说明、benchmark 记录）。
> 代码和运行产物仍在各自的 `week_*` 目录里，**没有移动**；2026-12-24 统一把散落的 `.md` 文档移到这里，并按周分目录。
> 文档里出现的相对路径按“原位置”书写，实际代码请到对应的 `week_*` 目录找（本索引第 3 节给了对照）。

## 1. 目录结构

```
python-demo/learning/
├─ week_1/  week_2/  week_3/  week_4_5_6/  week_8/   ← 代码、数据、模型
├─ records/                                     ← 所有记录文档（本目录）
│  ├─ README.md                                 ← 你正在看的索引
│  ├─ week_1/  11.19.md / 11.20/report.md / ... / week1-review.md
│  ├─ week_2/  README.md（CIFAR-10 项目说明）/ week2-review.md
│  ├─ week_3/  LOG.md / eval.md / week3-review.md
│  └─ week_4_5_6/
│     ├─ bench_result.md                        ← 模型/部署/端到端/参数扫描
│     ├─ deploy/README.md                       ← llama.cpp 启动说明
│     ├─ job/resume.md  job/interview.md        ← 简历 / 面试 5 问
│     └─ notes/{records,tech,papers}/*.md       ← 评测报告、周复盘、技术笔记、论文摘要
│          其中 docs/ 是 **RAG 知识库数据**（week_4_5_6/docs/），放到这里会让 RAG 索引失效
└─ ../rag-assistant/（独立仓库，另有自己的那份文档）
```

## 2. 你做了什么：按周总览

| 周 | 时间 | 主题 | 关键结果 | 代码 / 产物 | 记录文档 |
|---|---|---|---|---|---|
| Week 1 | 11.18–11.23 | Python + 数据清洗基础 | 用 conda `ai` 环境；pandas 缺失值处理、统计、首次 GPU 环境验证 | `week_1/11.19`、`11.20`、`11.23`、`ai-learning/` | `records/week_1/ai-learning/week1-review.md`、`11.20/report.md`、`11.20/缺失值练习.md`、`ai-learning/LOG.md` |
| Week 2 | 11.24–11.30 | CIFAR-10 图像分类（从零手写） | 3 卷积 + 2 全连接 CNN，验证集 **80.12%**，20 轮 8 分 34 秒 | `week_2/CIFAR-10/`、`Dataset/`、`mnist/`、`linear/` | `records/week_2/README.md`、`week2-review.md` |
| Week 3 | 12.01–12.05 | 本地 LLM 推理与评测 | Qwen2.5-1.5B/3B/7B 显存与速度账单；tokenizer、temperature、JSON 强制输出、多轮 chat、30 题规则评测（eval.md 三组对比） | `week_3/*.py`（day1_inference、tokenizer_lab、temperature、bench、day4_json、chat、eval） | `records/week_3/week3-review.md`、`LOG.md`、`eval.md` |
| Week 4 | 12.08–12.12 | RAG 基础 → 优化 | 向量检索（BGE + FAISS）、heading 切分、Rerank（跨段 R@1 90%→100%）、Prompt 后置 + 代码拦截（拒答 10%→90%）、阈值扫描、知识库扩到 380 chunk（R@3 95%） | `week_4_5_6/`（embedding、chunking、ingest、retrieve、answer、verify、eval_manual、eval_abc、threshold_scan） | `records/week_4_5_6/notes/records/eval_report.md`（§1–§9）、`学习记录_eval_report.md`、notes/tech/*、notes/papers/* |
| Week 5 | 12.13–12.19 | 服务化 + 多轮 + 3B 对照 | FastAPI `/query` + `timing`；多轮 Query Rewrite（~188ms）；3B 对照：拒答 100%、JSON 95%、可验证率 95%（1.5B 为 80%/60%/15%）；抽成独立仓库 | `week_4_5_6/app/main.py`、`cli.py`、`rewrite.py`、`eval_manual.py`；独立仓库 `rag-assistant` | `records/week_4_5_6/notes/records/week5-review.md`、`job/resume.md`、`job/interview.md` |
| Week 6 | 12.20–12.26 | 部署与量化 | llama.cpp GGUF 部署；Q4_K_M vs Q8_0 vs fp16；参数扫描 A–F；端到端延迟拆解（generate 76% / retrieve 24%）；部署决策记录 | `week_4_5_6/deploy/*`（benchmark、bench_e2e、quality_check、scan_params、rewrite_timing） | `records/week_4_5_6/bench_result.md`、`deploy/README.md`、`notes/records/学习记录_week6_day1_LOG.md` |
| Week 8 | 12.30–01.02 | 工具调用 Agent | 手写 ReAct 循环 + 3 工具（search_docs/read_doc/calculator）+ 护栏；19 题 6 类评测，三组对照 Agent 13/19 (68.4%) vs no_tool 10/19 (52.6%) vs rag_only 13/19；Prompt 优化后 18 题 8/18→13/18；失败归因 t07/t10–t12/t19 | `week_8/*.py`（agent、tools、cli、eval_agent、test_tools、day4_scenarios、day1_probe_tools）、`tasks.jsonl`、`results/` | `week_8/report.md`（主交付）、`week_8/README.md`、`week_8/results/day6_compare.md`、`records/week_4_5_6/job/resume.md`（新增 Agent bullet） |
| Week 7 | 12.28–01.03 | 推理性能分析 | baseline（并发 1/2/4/8，P95 nearest-rank）、prompt 长度×并发矩阵、KV cache 账本（公式 vs 实测 436MB）、混合负载 100 请求、投机解码（−3.4%~+2.9%）、RAG 分段 profile（generate 80%/rerank 19%）、FastAPI 异步修复（c4 wall 2.58→1.25s） | `week_4_5_6/perf/*`、`deploy/*` | `week_4_5_6/perf/perf_report.md`（9 章）、`perf/README.md`、`job/resume.md`、`job/interview.md` |

## 3. 想找什么 → 打开哪个文件

| 我想查…… | 记录文档 | 对应代码 / 产物 |
|---|---|---|
| 全部 RAG 评测报告（检索、rerank、prompt、阈值、扩容） | `week_4_5_6/notes/records/eval_report.md` | `week_4_5_6/eval_manual.py`、`eval_abc.py`、`threshold_scan.py`、`rag_evalset*.jsonl` |
| 评测集长什么样 / 30 题、gold 标注 | 同上 §1；`week_4_5_6/rag_evalset.jsonl`、`rag_evalset_v2.jsonl` | 同上 |
| 模型速度 / 显存账单 | `week_4_5_6/bench_result.md`（§1–§2） | `week_3/bench.py`、`week_3/week3-review.md` |
| llama.cpp 怎么启动、`-c`/`-np` 是什么 | `week_4_5_6/deploy/README.md` | `week_4_5_6/deploy/llama/llama-server.exe` |
| 参数扫描 A–F、部署决策 | `week_4_5_6/bench_result.md` §7–§9 | `week_4_5_6/deploy/scan_params.py`、`bench_A..F.json`、`scan_results.json`、`bench_curve_ab.png` |
| 端到端延迟（rewrite/retrieve/generate/verify） | `week_4_5_6/bench_result.md` §5–§6 | `week_4_5_6/deploy/bench_e2e.py`、`e2e_latency.json`、`rewrite_timing.py` |
| Q4/Q8 量化质量对比 | `week_4_5_6/bench_result.md` §7 | `week_4_5_6/deploy/quality_check.py`、`quality_check_q4/q8.jsonl` |
| 拒答阈值怎么选 | `week_4_5_6/notes/records/eval_report.md`；`threshold_scan.png` | `week_4_5_6/threshold_scan.py`、`scores.json` |
| Prompt 怎么写、防幻觉三层 | `week_4_5_6/notes/records/eval_report.md` §5–§7 | `week_4_5_6/answer.py`、`verify.py` |
| 切分 / FAISS / rerank / 评测指标科普 | `week_4_5_6/notes/tech/技术笔记_*.md` | `day2_chunking.py`、`retrieve.py` |
| 论文笔记（RAG、DPR、ColBERT、BGE、RAGAS） | `week_4_5_6/notes/papers/*.md` | —（也复制进 RAG 知识库 `docs/`） |
| 简历 / 面试稿 | `week_4_5_6/job/resume.md`、`interview.md`（含 Agent bullet / 5 问） | 独立仓库里也有同名文件 |
| Week 8 Agent 报告（架构/契约/评测/失败案例） | `week_8/report.md` | `week_8/agent.py`、`tools.py`、`eval_agent.py`、`tasks.jsonl` |
| Agent 三组评测 / 优化前后对比 | `week_8/results/day6_compare.md` | `week_8/results/eval_*_20270102_134201.json`、`eval_agent_temp0_*.json` |
| Agent 怎么跑（llama-server + 命令） | `week_8/README.md` | `week_8/cli.py`、`day4_scenarios.py`、`test_tools.py` |
| Week 7 推理性能报告（全） | `week_4_5_6/perf/perf_report.md` | `week_4_5_6/perf/*.py`、`perf/*.json` |
| baseline / prompt 矩阵 / 混合负载 / 投机解码原始数据 | `week_4_5_6/perf/{baseline,prompt_matrix,mixed_load,spec_test}.json` | `perf/benchmark.py`、`prompt_matrix.py`、`mixed_load.py`、`spec_test.py` |
| RAG 分段耗时与异步修复前后对比 | `week_4_5_6/perf/perf_report.md` §7 | `perf/profile_rag.py`、`perf/load_test.py`、`profile_rag.json`、`load_test_before.json`、`load_test_after.json` |
| 每周学了什么、踩了什么坑 | `records/week_*/*review.md`、`LOG.md` | — |

## 4. 独立仓库 `rag-assistant`

代码在 `C:/Users/27200/Documents/rag-assistant`（GitHub: `lkp0411/rag-assistant`），是 Week 5 结束后抽出的可部署版本，目录/README 见仓库根目录：

- `README.md`：架构、启动（local / http 两种后端）、评测结果表、运行方式、限制
- `bench_result.md`：Week 6 部署/量化/参数扫描完整记录（与 `records/week_4_5_6/bench_result.md` 同步）
- `eval/eval_report.md`：RAG 评测报告
- `resume.md` / `interview.md`：Week 6 定稿版
- `app/`、`eval/`、`deploy/`：可运行代码

## 5. 常用复跑命令（Week 4–8）

```powershell
conda activate ai
cd C:\Users\27200\Documents\deepseek-harness\default-workspace\python-demo\learning\week_4_5_6

# 检索
python cli.py "2025年中国新能源汽车出口量是多少？" --rerank

# 重建索引（docs/ → index/）
python ingest.py

# 30 题评测
python eval_manual.py --out eval_manual_new.csv --raw-out eval_manual_new_raw.jsonl

# llama.cpp：给 RAG 用（长 prompt 必须 16k）
deploy\llama\llama-server.exe -m models\gguf\qwen2.5-3b-instruct-q4_k_m.gguf `
  --host 127.0.0.1 --port 8080 -ngl 99 -c 16384 -np 4 --alias qwen2.5-3b-q4

# 基准 / 参数扫描 / 端到端
python deploy\benchmark.py
python deploy\scan_params.py A B C D E F
$env:RAG_BACKEND="http"; $env:LLAMA_ALIAS="qwen2.5-3b-q4"
python deploy\bench_e2e.py

# 服务
$env:RAG_BACKEND="http"; $env:LLAMA_ALIAS="qwen2.5-3b-q4"
uvicorn app.main:app --port 8000
```

## 6. 备注

- `week_4_5_6/docs/` 是 **RAG 知识库数据**（标题/正文会被 ingest 切块），不是记录文档，不要挪。
- `week_3/models/`、`week_4_5_6/models/` 下的 `README.md` 是模型卡，不是笔记，保留原处。
- 2026-12-24 迁移记录文档周目录：`week_1/...` → `records/week_1/...`；`week_4_5_6/bench_result.md`、`deploy/README.md`、`job/*`、`notes/**` → `records/week_4_5_6/...`。git 历史里用 `git log --follow` 可追到移动前。
