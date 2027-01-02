"""eval_agent.py — 跑 tasks.jsonl，自动评分 Agent / RAG / no_tool 三组。

用法（在 week_8 下）：
    python eval_agent.py                     # 三组都跑
    python eval_agent.py --baseline agent    # 只跑 agent
"""
import argparse
import json
import re
import time
from pathlib import Path

TASKS_FILE = Path(__file__).resolve().parent / "tasks.jsonl"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def load_tasks():
    return [json.loads(l) for l in TASKS_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]


def called_tools(trace):
    names = []
    for t in trace:
        if t.get("type") == "tool_calls":
            for c in t["calls"]:
                names.append(c["name"])
    return names


def score_one(task, result, trace,check_tools=True):
    """返回 (pass: bool, details: dict)。"""
    answer = (result or "").strip()
    tools = called_tools(trace)

    checks = {}

    # 1. 工具选择
    expected = set(task.get("expected_tools", []))
    called = set(tools)
    if check_tools and not task.get("must_refuse"):
        missing = expected - called
        checks["tools_ok"] = (len(missing) == 0)
        checks["missing_tools"] = sorted(missing)
    else:
        checks["tools_ok"] = True
        checks["missing_tools"] = []

    must_not = set(task.get("must_not_call", []))
    if check_tools:
        checks["no_forbidden"] = len(called & must_not) == 0
    else:
        checks["no_forbidden"] = True

    # 2. 关键字
    keywords = task.get("must_contain_any", [])
    if keywords:
        low = answer.lower()
        checks["keyword_ok"] = any(k.lower() in low for k in keywords)
    else:
        checks["keyword_ok"] = True

    # 3. 拒答
    if task.get("must_refuse"):
        checks["refuse_ok"] = ("无法确定" in answer) or ("无法" in answer)
    else:
        checks["refuse_ok"] = True

    # 4. 步数
    steps = len([t for t in trace if t.get("type") == "tool_calls"])
    max_steps = task.get("max_steps", 6)
    checks["steps_ok"] = steps <= max_steps

    # 5. 无循环
    checks["no_loop"] = not any("repeat" in str(t.get("content", "")) for t in trace if isinstance(t, dict)) and \
                        all(t.get("type") != "loop" for t in trace)

    passed = all(v for k, v in checks.items() if isinstance(v, bool))
    return passed, {"checks": checks, "tools": tools, "steps": steps, "answer_preview": answer[:200]}


# ============ 三组基线 ============

def run_agent(task):
    from agent import run
    r = run(task["question"], max_steps=task.get("max_steps", 6),
            history=task.get("history"))
    return r["answer"], r["trace"], r["steps"], r["elapsed_ms"], r["stopped_reason"]


def run_no_tool(task):
    """不带 tools 的裸模型直答。"""
    import httpx
    payload = {
        "model": "qwen2.5-3b-q4",
        "messages": [{"role": "user", "content": task["question"]}],
        "temperature": 0.1,
        "max_tokens": 300,
    }
    t0 = time.perf_counter()
    r = httpx.post("http://127.0.0.1:8080/v1/chat/completions", json=payload, timeout=120)
    r.raise_for_status()
    ans = r.json()["choices"][0]["message"]["content"].strip()
    return ans, [], 0, int((time.perf_counter() - t0) * 1000), "done"


def run_rag_only(task):
    """单轮 RAG：ask_rag（不循环、不调 calculator）。"""
    import sys
    from pathlib import Path as _P
    sys.path.append(str(_P(__file__).resolve().parent.parent / "week_4_5_6"))
    from answer import ask_rag
    t0 = time.perf_counter()
    ans, results, info = ask_rag(task["question"], top_k=5, use_rerank=False)
    return ans, [], 0, int((time.perf_counter() - t0) * 1000), info.get("stopped_reason", "done")


BASELINES = {
    "agent": run_agent,
    "no_tool": run_no_tool,
    "rag_only": run_rag_only,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", choices=["all", "agent", "no_tool", "rag_only"], default="all")
    args = ap.parse_args()

    tasks = load_tasks()
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")

    names = list(BASELINES) if args.baseline == "all" else [args.baseline]
    summary_all = {}

    for name in names:
        fn = BASELINES[name]
        passed = 0
        rows = []
        print(f"\n===== baseline: {name} =====")
        for t in tasks:
            try:
                ans, trace, steps, ms, reason = fn(t)
                check_tools = (name == "agent")  # 只有 agent 才检查工具调用
                ok, det = score_one(t, ans, trace, check_tools=check_tools)
            except Exception as e:
                ans, trace, steps, ms, reason = f"ERROR: {type(e).__name__}: {e}", [], 0, 0, "error"
                ok, det = False, {"checks": {"exception": False}}
            passed += int(ok)
            row = {
                "id": t["id"], "type": t["type"], "pass": ok,
                "steps": steps, "elapsed_ms": ms, "reason": reason,
                "answer": ans, "tools": det.get("tools", []),
                "checks": det.get("checks", {}),
            }
            rows.append(row)
            mark = "✅" if ok else "❌"
            print(f"{mark} {t['id']} [{t['type']:10s}] steps={steps} {ms}ms  {ans[:60]}")

        rate = passed / len(tasks) * 100
        summary_all[name] = {"pass": passed, "total": len(tasks), "rate": round(rate, 1), "rows": rows}
        print(f"\n{name}: {passed}/{len(tasks)} = {rate:.1f}%")

        out = RESULTS_DIR / f"eval_{name}_{stamp}.json"
        out.write_text(json.dumps(summary_all[name], ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写入 {out}")

    if len(summary_all) > 1:
        print("\n===== 汇总 =====")
        for k, v in summary_all.items():
            print(f"{k:10s} {v['pass']:2d}/{v['total']} = {v['rate']}%")


if __name__ == "__main__":
    main()
