"""day4_scenarios.py — 4 类场景护栏实测。

检查：
1. multi_tool   → 必须调 search_docs 和 calculator
2. no_answer    → 必须调 search_docs，且最终拒答
3. pure_calc    → 必须调 calculator，不调 search_docs
4. chat         → 不调任何工具
"""
import json
from agent import run

CASES = [
    ("multi_tool",
     "2025年中国新能源汽车出口量占国内销量的百分比是多少？",
     {"must_call": ["search_docs", "calculator"], "must_refuse": False}),
    ("no_answer",
     "2024年中国载人登月任务的具体进展如何？",
     {"must_call": ["search_docs"], "must_refuse": True}),
    ("pure_calc",
     "请计算 (1387.5 / 1662.6) * 100 的结果",
     {"must_call": ["calculator"], "must_not_call": ["search_docs"]}),
    ("chat",
     "你好，请用一句话介绍一下你自己",
     {"must_not_call": ["search_docs", "calculator"]}),
]

def called_tools(trace):
    names = []
    for t in trace:
        if t["type"] == "tool_calls":
            for c in t["calls"]:
                names.append(c["tool"])
    return names

def main():
    for name, question, expect in CASES:
        print(f"\n{'='*60}\n📋 场景: {name}\n👤 {question}\n")
        result = run(question, verbose=True)

        tools = called_tools(result["trace"])
        ans = result["answer"]

        print(f"\n📊 tools called: {tools}")
        print(f"📊 steps={result['steps']} elapsed={result['elapsed_ms']}ms reason={result['stopped_reason']}")
        print(f"📊 answer: {ans[:200]}")

        # 检查
        ok = True
        for t in expect.get("must_call", []):
            if t not in tools:
                print(f"❌ 期望调用 {t}，实际没有")
                ok = False
        for t in expect.get("must_not_call", []):
            if t in tools:
                print(f"❌ 不应调用 {t}，实际调了")
                ok = False
        if expect.get("must_refuse") and "无法确定" not in ans:
            print(f"❌ 期望拒答，实际没有出现「无法确定」")
            ok = False

        print("✅ PASS" if ok else "❌ FAIL")


if __name__ == "__main__":
    main()