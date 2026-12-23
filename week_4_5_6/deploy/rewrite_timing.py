"""Day 5 收尾：测多轮改写（rewrite）的耗时。

有 history 时 ask_rag 会先调一次 Qwen 把追问改写成独立问题，
这里用 3 个追问测 rewrite_ms，结果写 rewrite_timing.json。
需要 llama-server 已启动（alias=qwen2.5-3b-q4）。
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("RAG_BACKEND", "http")
os.environ.setdefault("LLAMA_ALIAS", "qwen2.5-3b-q4")

from answer import ask_rag  # noqa: E402

history = [
    {"role": "user", "content": "十五五规划纲要的主要目标是什么？"},
    {"role": "assistant",
     "content": "根据资料，主要目标包括：全社会研发经费投入年均增长7%以上，"
                "城镇调查失业率控制在5.5%以下等。"},
]
followups = [
    "那其中研发经费投入目标是多少？",
    "它的城镇调查失业率目标呢？",
    "这些主要目标是在哪一章提出的？",
]

rows = []
for q in followups:
    ans, results, info = ask_rag(q, top_k=5, use_rerank=True, history=history)
    rows.append({
        "question": q,
        "rewritten_query": info.get("rewritten_query"),
        "timing": info.get("timing"),
    })
    print(q, "->", info.get("rewritten_query"), info.get("timing"))

out = Path(__file__).resolve().parent / "rewrite_timing.json"
out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
print("已写入", out)
