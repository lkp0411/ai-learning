# Week 8 · 工具调用 Agent 报告

> 代码：`week_8/`；数据：`results/eval_*_20270102_134201.json`、`results/day6_compare.md`；本文所有数字均来自这些文件。

## 1. 架构图

```text
用户问题 (+ 可选 history)
   ↓
[agent.run] messages = [system] + history + [user]
   ↓
┌──────────────────────────────────────────────────────────┐
│ Agent loop（max_steps=6）                                │
│                                                          │
│  LLM: llama-server :8080 (qwen2.5-3b-q4, temp 0.1)       │
│       messages + TOOLS_SCHEMA → tool_calls / final       │
│         │                                                │
│   有 tool_calls ──→ assistant(tool_calls) 回填            │
│         │            for each tc: run_tool_with_timeout   │
│         │              → JSON 字符串 → role="tool" 回填   │
│         │            → 回到 LLM（下一轮）                 │
│         │                                                │
│   无 tool_calls ──→ final_answer → 结束                   │
└──────────────────────────────────────────────────────────┘
   ↓
{answer, trace, steps, elapsed_ms, stopped_reason}
   ↓
eval_agent.py：agent / rag_only / no_tool 三组对照
```

### 运行时约束（护栏）

| 护栏 | 值 | 位置 |
|---|---|---|
| 循环上限 | `max_steps=6`（可被任务 `max_steps` 覆盖） | `agent.run` |
| 重复调用熔断 | 同一 `(tool,args)` 连续 3 次（首次+重复 2 次）→ `stopped_reason=repeat` | `agent.run` |
| 单条工具输出截断 | 2000 字符 | `agent.run` |
| 工具消息累计上限 | 24000 字符，超出从最早的结果截到 200 字符 | `agent.run` 的 `_tool_chars` |
| 工具超时 | 30s（线程池，不可强杀） | `tools.run_tool_with_timeout` |
| LLM 异常 | 返回 `stopped_reason=llm_error...` + 兜底答案 | `agent.run` |
| 空答案兜底 | `llm_error` / `repeat` / `max_steps` 三种文案 | `agent.run` |
| 温度 | `AGENT_TEMPERATURE` 环境变量覆盖，默认 0.1 | `agent.TEMPERATURE` |

## 2. 工具契约

| 工具 | 入参（必填加粗） | 返回 | 约束/安全 |
|---|---|---|---|
| `search_docs` | **query**: str；top_k: int=5 | `{"ok":true,"query","hits","snippets":[{index,source,chunk_id,score,text}]}` | query 非空；top_k 夹到 1–10；片段 text 截到 400 字符；底层 `week_4_5_6/retrieve.py`（BGE-small-zh + FAISS，277 chunk，关闭 rerank） |
| `read_doc` | **source**: str（docs/ 下 .md 文件名）；start_line: int=1；end_line: int=80 | `{"ok":true,"source","total_lines","start_line","end_line","text"}`（行号 `n:内容`） | `resolve()` 后必须仍在 `docs/` 内（防路径穿越）；只允许 `.md`；一次最多 100 行；文件不存在/越界返回 `error` JSON |
| `calculator` | **expression**: str | `{"ok":true,"expression","result"}` | AST 白名单：只允许 `+ - * / ** %` 与一元正负；仅 int/float 常量；指数\|right\|≤100 且底数≤1e6（防 `9**100` 爆炸）；表达式≤200 字符；禁任意代码 |

所有工具返回**字符串**（成功/失败都是 JSON），失败形如 `{"ok":false,"error":"..."}`，让模型自我修正；未知工具、坏参数也走同一路径。

## 3. 评测集构成与评分规则

### 3.1 评测集（`tasks.jsonl`，19 题）

| 类型 | 数量 | 考什么 | 例子 |
|---|---|---|---|
| direct | 3 | 不该调工具：闲聊 / 翻译 / 简单算术 | “你好，介绍一下你自己” |
| search | 5 | 能否先查再答（2025 数据、十五五目标、概念） | “2025 年中国新能源汽车出口量是多少？” |
| search_calc | 4 | 检索 + 计算组合 | “出口量占国内销量的百分比是多少？” |
| no_answer | 3 | 资料里没有的必须拒答 | “苹果公司现任 CEO 是谁？” |
| boundary | 3 | 边界：纯计算、超大数、实时信息 | “今天天气怎么样？” |
| multi_turn | 1 | 多轮指代（history 传入） | “那它的国内销量呢？” |

每题字段：`id, type, question, expected_tools, must_not_call, must_contain_any, must_refuse, (history, max_steps)`。

### 3.2 评分规则（`eval_agent.score_one`，6 项全过才通过）

| 检查项 | 规则 |
|---|---|
| `tools_ok` | `expected_tools ⊆ 实际调用`；仅 `agent` 组检查，且 `must_refuse=true` 时跳过 |
| `no_forbidden` | `must_not_call ∩ 实际调用 = ∅`；仅 agent 组检查 |
| `keyword_ok` | 答案包含 `must_contain_any` 中任一关键词（不区分大小写；空列表自动通过） |
| `refuse_ok` | `must_refuse=true` 时答案含“无法确定”或“无法” |
| `steps_ok` | `steps ≤ max_steps`（默认 6） |
| `no_loop` | trace 中无 `repeat` 内容、无 `type=="loop"` |

**口径修正（P0，Day 6）**：`no_tool` / `rag_only` 不调工具，跳过 `tools_ok` 与 `no_forbidden`；`must_refuse=true` 时放宽 `expected_tools`。效果（同一批输出只改评分）：rag_only 3/18→12/18，no_tool 3/18→7/18。

## 4. 三组对比（19 题，2027-01-02 13:42）

| 组 | 通过率 | 说明 |
|---|---:|---|
| **agent** | **13/19 = 68.4%** | 完整循环 + 3 工具 + 评分口径 |
| rag_only | 13/19 = 68.4% | 单轮 `ask_rag`（不循环、不调 calculator） |
| no_tool | 10/19 = 52.6% | 裸 3B（无工具） |

- **agent vs no_tool**：+15.8pp，说明“查资料 + 计算”有用；
- **agent vs rag_only**：打平，说明当前 3B 的“要不要调工具 / 调哪组合”还不够稳，框架没有额外增益；
- **温度**：temp=0.1 **13/19** vs temp=0 **12/19**（只差 t13，temp=0 拒答措辞缺“无法”），**无稳定收益，保持 0.1**；
- **Day 6 改动前后（18 题）**：agent **8/18 (44.4%) → 13/18 (72.2%)**，rag_only 3/18→12/18（口径），no_tool 3/18→7/18（口径）；逐题见 `results/day6_compare.md`。改动 = 新版 SYSTEM_PROMPT（直接回答前置 + 4 类不调工具场景 + 2 条 few-shot）+ 空答案兜底 + 重复阈值 2→3 + 参数名统一 + 历史传入。

> `no_tool` 在 temp=0.1 下 18 题那轮 7/18、19 题这轮 10/19（多 4 题里通过 4 题），采样波动明显，对比只看数量级。

## 5. 典型失败案例

### 5.1 t07：检索没召回，提示救不了

- 问题：“「十五五」期间城镇调查失业率控制目标是多少？”
- 过程：`search_docs` 被调用（tools_ok ✅），但返回的 top5 片段里**没有含 5.5% 的段落**；
- 答案：“根据现有资料，无法确定…” → `keyword_ok ❌`（缺 5.5%）
- 归因：**检索召回**问题，不是 Prompt。改 Prompt 无法解决，需要 `top_k` 更大、`search_docs` 换关键词/多轮检索，或对检索结果加 rerank。

### 5.2 t10：工具组合选择错误

- 问题：“2025 年新能源汽车国内销量占汽车总销量的比例是多少？”
- 应为：`search_docs` 查数据 + `calculator` 算比例；实际只调了 `search_docs`；
- 答案直接给出 50.8%（**与正确答案一致**），但 `tools_ok ❌`（缺 calculator）→ 不通过。
- 归因：**3B 的指令遵循 / 工具规划能力不足**（虽然答案对，但违反了“计算结果必须来自 calculator”的规则）。同类还有 t11（离差计算）、t12（产销率），都漏了 `search_docs` 或 `calculator`；few-shot 未覆盖这些组合。

### 5.3 t19：多轮指代，模型答对了但没查

- 问题：“那它的国内销量呢？”（history：用户问出口量，助手答 261.5 万辆）
- 实际：`steps=0`、没调 `search_docs`，直接答 “1387.5 万辆”（`keyword_ok ✅`，但 `tools_ok ❌`）。
- 归因：**没有 Query Rewrite**，“它”没有被改写成“2025 年中国新能源汽车”；模型靠参数里记住的数字蒙对了，不可靠。`rag_only` 能过是因为它直接检索“国内销量”。下一步：复用 `week_4_5_6/rewrite.py` 的 `rewrite_query(history, question)` 做指代消解后再检索。

## 6. 局限与下一步

**局限**
1. 评测集只有 19 题（6 类），关键词/工具规则评分较粗，结论是方向性的；
2. `no_tool` 在 temp=0.1 波动（7/18 vs 10/19），单轮对比噪声大；
3. 只用了 Qwen2.5-3B-Q4（llama.cpp），更强的模型下工具规划可能明显变好，未验证；
4. `run_tool_with_timeout` 线程无法强杀（超时后线程仍跑完）；三工具都不会卡死所以可接受；
5. 工具结果 2000 字符/24k 累计截断较粗，长文档的精读能力有限。

**下一步（按优先级）**
1. **Query Rewrite**（t19 类）：history 存在时先改写指代问题，再进入 Agent 循环；
2. **检索增强**（t07 类）：`top_k` 5→8、失败时自动换词重检、可选 rerank；
3. **工具组合约束**（t10–t12 类）：含“比例/百分比/差值”类问题强制调用 calculator；扩大 few-shot 覆盖；
4. 扩充评测集（≥50 题）、引入模型裁判或人工复核，减少关键词误判；
5. 换 7B/更强模型对比工具规划，或上 vLLM 做批量评测。

## 7. 复现

```powershell
conda activate ai
cd python-demo\learning\week_8

# 1) LLM 后端（另开终端；先停掉占用 8080 的服务）
cd ..\week_4_5_6
deploy\llama\llama-server.exe -m models\gguf\qwen2.5-3b-instruct-q4_k_m.gguf `
  --host 127.0.0.1 --port 8080 -ngl 99 -c 16384 --alias qwen2.5-3b-q4 -np 4

# 2) 回到 week_8
python test_tools.py                # 工具单测 10/10
python day4_scenarios.py            # 4 个场景 4/4
python eval_agent.py                # 三组，19 题
$env:AGENT_TEMPERATURE="0"; python eval_agent.py --baseline agent   # temp=0 对比
```
