"""week_8/agent.py — 手写最小 Agent 循环。

流程：
    question
      ↓
    [LLM #1: messages + tools schema]
      ↓
    tool_calls? ──是──→ 执行工具 → append(role="tool") → 回到 LLM
      │
      否
      ↓
    content = final_answer

护栏：
- max_steps=6：循环上限
- 同一 (tool, args) 连续调用 3 次（首次 + 重复 2 次）→ 停并报循环
- 单条工具输出超 2000 字符 → 截断
- 工具报错 → 返回 error JSON 让模型自我修正
"""
import json
import os
import time
import httpx

from tools import TOOLS_SCHEMA, run_tool

MAX_CONTEXT_CHARS = 24000   # tool 消息累计字符上限，约 8–12K token

LLAMA_URL = "http://127.0.0.1:8080/v1/chat/completions"
LLAMA_ALIAS = "qwen2.5-3b-q4"
TEMPERATURE = float(os.environ.get("AGENT_TEMPERATURE", "0.1"))  # 采样温度，可用环境变量覆盖（temp=0 对比用）

SYSTEM_PROMPT = """你是一个严谨的助手，可以使用工具回答问题。

【什么时候直接回答、不调工具、不拒答】
- 打招呼、自我介绍、闲聊 → 直接自然回答。
- 翻译、改写、总结一段给定文字 → 直接回答。
- 简单算术题（如 3+4、9**100 这种纯计算）→ 调 calculator 算，不要拒答。
- 问“今天天气/新闻”这类你知道不掌握实时信息的问题 → 直接说不知道，不要编。

【什么时候调 search_docs】
- 问题涉及具体年份的政策、统计数据、专业概念、文档里的事实（如“2025 出口量”“十五五目标”“什么是新质生产力”）。
- 一次检索不理想（片段不含答案）→ 换关键词再检一次，或对最相关文件用 read_doc。
- 检索到的片段与问题无关 → 不要硬答，回答「根据现有资料，无法确定」。

【什么时候必须调 calculator】
- 任何涉及加减乘除、百分比、增长率、差值的计算，必须先调 calculator，禁止心算。
- 如果答案里出现计算结果，必须来自 calculator 的返回值。

【禁止】
- 禁止用你记忆里的 2025 年及以后的数据回答（必须检索）。
- 禁止编造 [编号]；每个 [n] 必须对应 search_docs 返回的 snippet index。
- 禁止一次调用超过 3 个工具。

【示例 1：直接答（不调工具）】
用户：你好，介绍一下你自己。
助手：你好！我是一个可以查资料、做计算的 AI 助手。

【示例 2：检索 + 计算】
用户：2025 年新能源汽车出口量占国内销量百分比？
助手：(先 search_docs("2025新能源出口量")，再 search_docs("2025新能源国内销量")，再 calculator("(261.5/1387.5)*100")) → 回答：18.84% [1][2]
"""

def run(question: str, max_steps: int = 6, history=None, verbose=False):
    """运行 Agent 循环。

    返回: {"answer": str, "trace": list[dict], "steps": int, "elapsed_ms": int, "stopped_reason": str}
    """
    t0 = time.perf_counter()

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": question})

    trace = []
    stopped_reason = "done"  # 正常结束
    last_call_key = None  # 上一次调用的 (name, args)
    repeat_count = 0      # 连续重复次数
    call_counter = 0
    final_answer = ""

    def _tool_chars(msgs):
        """统计所有 role='tool' 消息的字符总数。"""
        return sum(
            len(m.get("content") or "")
            for m in msgs if m.get("role") == "tool"
        )
    
    client = httpx.Client(timeout=180)

    for step in range(1, max_steps + 1):
        # 1. 请求 LLM
        payload = {
            "model": LLAMA_ALIAS,
            "messages": messages,
            "tools": TOOLS_SCHEMA,
            "tool_choice": "auto",
            "temperature": TEMPERATURE,
            "max_tokens": 1024,
        }
        try:
            r = client.post(LLAMA_URL, json=payload)
            r.raise_for_status()
        except Exception as e:
            stopped_reason = f"llm_error: {type(e).__name__}: {e}"
            break

        msg = r.json()["choices"][0]["message"]
        tool_calls = msg.get("tool_calls") or []

        # 2. 如果没有工具调用 → 结束
        if not tool_calls:
            final_answer = (msg.get("content") or "").strip()
            trace.append({
                "step": step, "type": "final",
                "content": final_answer,
            })
            if verbose:
                print(f"[step {step}] ✅ final: {final_answer[:120]}")
            break

        # 3. 有工具调用：先把 assistant 的原始消息 append 回去
        # ⚠️ 顺序很重要：assistant message 必须带 tool_calls，否则模型的后续对话上下文错乱
        messages.append({
            "role": "assistant",
            "content": msg.get("content"),       # 可能是 null 或 ""
            "tool_calls": tool_calls,
        })

        # 4. 逐个执行工具，append role="tool"
        step_obs = []
        for tc in tool_calls:
            call_counter += 1
            fn = tc.get("function",{})
            name = fn.get("name","")
            args_str = fn.get("arguments","{}")
            tc_id = tc.get("id") or f"call_{step}_{call_counter}"

            # 4.1 解析 arguments
            try:
                args = json.loads(args_str) if isinstance(args_str, str) else (args_str or {})
            except json.JSONDecodeError as e:
                result_str = json.dumps(
                    {"ok": False, "error": f"arguments 不是合法 JSON: {e}"},
                    ensure_ascii=False,
                )
                args = None

            # 4.2 循环检测（同 name + 同 args 连续调用 3 次 = 重复 2 次 → 停）
            if args is not None:
                key = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
                if key == last_call_key:
                    repeat_count += 1
                else:
                    last_call_key = key
                    repeat_count = 1
                if repeat_count >= 3:
                    stopped_reason = f"repeat: {name} 连续重复调用 {repeat_count} 次，疑似死循环"
                    messages.append({
                        "role": "tool", "tool_call_id": tc_id,
                        "content": json.dumps(
                            {"ok": False, "error": "重复调用，停止"}, ensure_ascii=False
                        ),
                    })
                    if verbose:
                        print(f"[step {step}] ⛔ {stopped_reason}")
                    break

            # 4.3 执行工具
            if args is not None:
                t_tool = time.perf_counter()
                result_str = run_tool(name, args)
                tool_ms = int((time.perf_counter() - t_tool) * 1000)
            else:
                tool_ms = 0

            # 4.4 观察截断（防止上下文爆炸）
            if len(result_str) > 2000:
                result_str = result_str[:2000] + "…(已截断)"

            # 4.5 append tool 消息
            messages.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "content": result_str,
            })

            # 🔴 新增：累计上下文截断
            # 若 tool 消息总量超上限，从最早的开始截短
            while _tool_chars(messages) > MAX_CONTEXT_CHARS:
                shrunk = False
                for m in messages:
                    if m.get("role") == "tool" and len(m.get("content") or "") > 200:
                        m["content"] = m["content"][:200] + "…(早期结果已截断)"
                        shrunk = True
                        break
                if not shrunk:
                    break  # 没有可截断的了，跳出

            step_obs.append({
                "tool": name,
                "name": name,
                "args": args,
                "result_preview": result_str[:200],
                "ms": tool_ms,
                "tc_id": tc_id,
            })

            if verbose:
                print(f"[step {step}] 🔧 {name}({json.dumps(args or {}, ensure_ascii=False)[:100]}) → {result_str[:100]}")

        trace.append({
            "step": step, "type": "tool_calls",
            "calls": step_obs,
        })

        if stopped_reason != "done":
            break
    else:
        # for 循环正常结束都没 break → 达到 max_steps
        stopped_reason = f"max_steps={max_steps} reached"
        #max_steps 触发时给兜底答案
        if not final_answer:
            final_answer = "抱歉，这个问题我没能在限定步数内完成，请换一种问法。"

    elapsed = int((time.perf_counter() - t0) * 1000)

    # 兜底：任何路径结束时如果答案为空，给一个默认
    if not final_answer:
        if stopped_reason.startswith("llm_error"):
            final_answer = "抱歉，模型服务暂时不可用，请稍后再试。"
        elif stopped_reason.startswith("repeat"):
            final_answer = "抱歉，检索多次没有进展，无法给出可靠答案。"
        else:
            final_answer = "抱歉，这个问题我没能在限定步数内完成。"

    return {
        "answer": final_answer,
        "trace": trace,
        "steps": len([t for t in trace if t["type"] == "tool_calls"]),
        "elapsed_ms": elapsed,
        "stopped_reason": stopped_reason,
    }
