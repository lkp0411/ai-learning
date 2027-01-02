# Week 8 · 工具调用 Agent（手写 ReAct 循环）

一个**不依赖 LangChain** 的最小 Agent：手写循环 + JSON Schema 工具契约 + 护栏 + 19 题自动评测。
模型后端是本地 llama.cpp 的 Qwen2.5-3B-Q4（OpenAI 兼容接口），检索复用 Week 4 的 BGE + FAISS 知识库。

- 架构/工具契约/评测规则/失败案例 → [`report.md`](report.md)
- Day 6 优化前后对比 → [`results/day6_compare.md`](results/day6_compare.md)

## 快速开始

```powershell
conda activate ai

# 1) 启动 LLM 后端（另开终端；8080，alias 必须 qwen2.5-3b-q4）
cd week_4_5_6
deploy\llama\llama-server.exe -m models\gguf\qwen2.5-3b-instruct-q4_k_m.gguf `
  --host 127.0.0.1 --port 8080 -ngl 99 -c 16384 --alias qwen2.5-3b-q4 -np 4

# 2) 回到 week_8
python cli.py "2025年中国新能源汽车出口量是多少？"
python test_tools.py          # 工具单测 10/10
python day4_scenarios.py      # 4 个场景（多工具/拒答/纯计算/闲聊）
python eval_agent.py          # 三组基线，19 题
$env:AGENT_TEMPERATURE="0"; python eval_agent.py --baseline agent   # temp=0 对比
```

## 目录

| 文件 | 内容 |
|---|---|
| `agent.py` | Agent 主循环：`run(question, max_steps=6, history=None)`；SYSTEM_PROMPT、护栏、兜底 |
| `tools.py` | 3 个工具的 JSON Schema + 执行器：`search_docs` / `read_doc` / `calculator` |
| `cli.py` | 交互式命令行入口（`exit` 退出 / `clear` 清空历史） |
| `tasks.jsonl` | 19 题评测集（direct / search / search_calc / no_answer / boundary / multi_turn） |
| `eval_agent.py` | 三组对照评测（agent / rag_only / no_tool）+ 6 项自动评分 |
| `day1_probe_tools.py` | Day 1：探测 llama-server 的 `tool_calls` 协议 |
| `day4_scenarios.py` | Day 4：4 个固定场景的验收 |
| `test_tools.py` | 工具单元测试（参数校验、路径越界、AST 白名单、超时等） |
| `results/` | 带时间戳的评测 JSON、`day6_compare.md` |
| `report.md` | **主交付**：架构 / 契约 / 评测规则 / 对比 / 失败案例 / 局限 |

## 架构

```text
question
  ↓
[LLM #1: messages + tools schema]
  ↓
返回 assistant message
  ├─ 有 tool_calls（可能多个）
  │     ↓
  │   for each tc: run_tool_with_timeout(name, args) → JSON 字符串
  │     ↓
  │   messages.append(assistant 原始 message 含 tool_calls)
  │   messages.append({"role": "tool", "tool_call_id": id, "content": 结果})
  │     ↓
  │   回到 LLM #2（循环，max_steps=6）
  │
  └─ 无 tool_calls → content 就是 final_answer → 返回
```

### 护栏

- `max_steps=6`：循环上限；
- 同一 `(tool, args)` **连续**重复 3 次（首次 + 重复 2 次）→ 停止，`stopped_reason=repeat`；
- 单条工具输出 > 2000 字符截断；累计 tool 消息 > 24000 字符时从最早结果截到 200 字符；
- 工具超时 30s；工具报错回传 `{"ok": false, "error": "..."}` 让模型自我修正；
- `llm_error` / `repeat` / `max_steps` 结束都保证有非空兜底答案。

## 工具

| 工具 | 入参 | 作用 | 约束 |
|---|---|---|---|
| `search_docs` | `query`（必填）、`top_k`=5 | 在 Week 4 知识库（277 chunk）检索，返回带编号片段 | 片段截 400 字符；top_k 夹 1–10；不启用 rerank |
| `read_doc` | `source`（必填）、`start_line`=1、`end_line`=80 | 读 `docs/` 下某个 .md 的行窗口 | 路径必须仍在 docs/ 内；仅 .md；每次最多 100 行 |
| `calculator` | `expression`（必填） | 算数学表达式 | AST 白名单 `+ - * / ** %`，禁任意代码，表达式 ≤200 字符，防大次方 |

## 评测结果（19 题，temp=0.1）

| 组 | 通过率 |
|---|---:|
| **agent** | **13/19 = 68.4%** |
| rag_only | 13/19 = 68.4% |
| no_tool | 10/19 = 52.6% |
| agent（temp=0） | 12/19 = 63.2% |

- 评分：6 项检查全过才通过（`tools_ok` / `no_forbidden` / `keyword_ok` / `refuse_ok` / `steps_ok` / `no_loop`）；`no_tool`、`rag_only` 跳过工具检查，`must_refuse=true` 时跳过 `expected_tools`。
- Day 6 优化（新版 SYSTEM_PROMPT + 兜底 + 重复阈值 3 + 参数名修复）后 18 题：**8/18 → 13/18**。
- 已知失败：t07（检索没召回 5.5% 片段）、t10/t11/t12（工具组合选错：漏调 calculator/search_docs）、t19（多轮指代未做 query rewrite）。详见 `report.md` §5。

## 已知限制

- 评测集仅 19 题，关键词/工具规则较粗；
- temp=0.1 采样下 `no_tool` 有波动（7/18 vs 10/19）；
- 只在 Qwen2.5-3B-Q4 上验证；多轮 query rewrite、rerank、失败自动换词重检未做；
- 超时用线程实现，超时后线程不会强制终止（三工具可接受）。
