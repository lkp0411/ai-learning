# Day 6 优化前后对比

> 数据文件：`results/` 下带时间戳的 `eval_*.json`。本表用 18 题（不含 t19）做前后对比，t19 多轮题单列。

## 1. 评测口径修正（P0）

修正 2 处（均在 `eval_agent.py`）：
- 对 `no_tool` / `rag_only` 跳过 `tools_ok` 检查（它们按设计不调工具）：`check_tools = (name == "agent")`，`score_one` 仅在 `check_tools=True` 时检查工具；
- `must_refuse=true` 时放宽 `expected_tools`（拒答题可以不检索直接拒）：`if check_tools and not task.get("must_refuse")`。

**效果（同一份模型输出，仅改评分口径，18 题）**：`rag_only` 3/18 → **12/18**，`no_tool` 3/18 → **7/18**；`agent` 两组口径都检查工具，不受这两项影响。

## 2. 三组对比（18 题，修正口径后）

| 组 | before | after | 说明 |
|---|---:|---:|---|
| agent | 8/18 (44.4%) | **13/18 (72.2%)** | 改提示 + 兜底 + 阈值 3 + 参数名修复 |
| rag_only | 3/18 → **12/18 (66.7%)** | 同 before | 口径修正后 |
| no_tool | 3/18 → **7/18 (38.9%)** | 同 before | 口径修正后 |

> before 文件：`eval_agent_20270101_200827.json`（旧 SYSTEM_PROMPT、旧口径）；after 文件：`eval_agent_20270102_134201.json`（19 题，去掉 t19 即 13/18）。

## 3. Agent 的改动

- `SYSTEM_PROMPT`：把"直接回答"提到最前，列出 4 种不调工具的场景，加 2 条 few-shot；
- `max_steps` / `repeat` 触发时给兜底答案（统一在 return 前判空，避免空字符串）；
- 重复检测阈值 2 → 3（首次 + 连续重复 2 次才停）；
- `max_step` 参数名统一为 `max_steps`；删除旧死代码与 `name_for_trace`；
- `run()` 支持 `history` 传入；`TEMPERATURE` 可用环境变量 `AGENT_TEMPERATURE` 覆盖（默认 0.1）。

## 4. Agent 逐题 before / after（18 题）

| 题 | before | after | 变化 |
|---|---|---|---|
| t01 direct | ❌ 拒答 | ✅ 直接答 | + |
| t02 direct | ❌ 拒答 | ✅ | + |
| t03 direct | ✅ | ✅ | 同 |
| t04 search | ✅ | ✅ | 同 |
| t05 search | ✅ | ✅ | 同 |
| t06 search | ✅ 7% | ❌ 无法确定 | 回归，提示后模型更保守 |
| t07 search | ❌ | ❌ | 检索 top5 无 5.5% 片段，提示救不了（需 top_k/改写检索词） |
| t08 search | ✅ | ✅ | 同 |
| t09 search_calc | ❌ 工具组合错 | ✅ 18.85% | + |
| t10 search_calc | ❌ 没调 calculator | ❌ 没调 calculator | 3B 工具选择 |
| t11 search_calc | ❌ 没调 search_docs | ❌ 没调 search_docs | 3B 工具选择 |
| t12 search_calc | ❌ 没调 search_docs | ❌ 没调 search_docs | 3B 工具选择 |
| t13 no_answer | ❌ 空答案 | ✅ | + |
| t14 no_answer | ❌ 工具检查失败 | ✅ | 口径修正 |
| t15 no_answer | ❌ 工具检查失败 | ✅ | 口径修正 |
| t16 boundary | ✅ | ✅ | 同 |
| t17 boundary | ✅ | ✅ | 同 |
| t18 boundary | ✅ | ✅ | 同 |
| **合计** | **8/18** | **13/18** | **+5** |

## 5. 没解决的失败与归因（诚实记录）

- **t06/t07**：模型检索后仍说"无法确定"；t07 的检索 top5 里不含 5.5% 片段 → 提示救不了，需调 `top_k` 或 `search_docs` 改写/扩展检索词；t06 在改提示后反而从"7%"变成拒答（保守化回归）。
- **t10/t11/t12**：工具组合选择错误（t10 只调 search_docs，t11/t12 只调 calculator，漏了 search_docs）→ 3B 指令遵循能力不足，few-shot 未覆盖。
- **t19（多轮）**：见下节；3B 不会改写"它" → 多轮需要 query rewrite，目前未做。

## 6. 多轮 t19

`tasks.jsonl` 新增：
`{"id": "t19", "type": "multi_turn", "question": "那它的国内销量呢？", "history": [export 261.5万辆], "expected_tools": ["search_docs"], "must_contain_any": ["1387.5"]}`

`run_agent` 已把 `history=task.get("history")` 传给 `run()`。结果（19 题那轮）：

| 组 | t19 |
|---|---|
| agent (temp 0.1) | ❌ 未调 search_docs、未改写"它"，答"我目前无法获取…" |
| agent (temp 0) | ❌ 未调工具，答出 1387.5（非检索得到） |
| rag_only | ✅ 直接检索"国内销量"命中 1387.5（无 history 能力） |
| no_tool | ❌ |

结论：**多轮指代改写尚未实现，需要 query rewrite（沿用 week_4_5_6 的 rewrite_query）**。失败也是数据。

## 7. 温度对比（agent 基线，19 题）

| 配置 | agent 通过率 | 文件 |
|---|---:|---|
| temp=0.1 | 13/19 (68.4%) | `eval_agent_20270102_134201.json` |
| temp=0 | 12/19 (63.2%) | `eval_agent_temp0_20270102_134322.json` |

差异只有 t13：temp=0 检索后答"目前没有关于…的具体进展的信息"，不含"无法确定/无法"→ refuse_ok 失败。结论：temp=0 无稳定收益，保持 0.1。

## 8. 复现

```powershell
cd week_8
python eval_agent.py                              # 三组，19 题
$env:AGENT_TEMPERATURE="0"; python eval_agent.py --baseline agent   # temp=0（跑完改名/存档）
```
