"""KV cache 量化质量抽样：用真实 RAG 长 prompt 链路抽 5 题。

与 deploy/quality_check.py（闭卷短问答）互补：这里走 answer.ask_rag，
会检索 5 段资料、拼成约 2000 token 的 prompt，才能真正考验
"长上下文里引用远端资料"的能力。需要 llama-server 已启动（HTTP 后端）。

用法：
    $env:RAG_BACKEND="http"; $env:LLAMA_ALIAS="qwen2.5-3b-q4"
    python perf/kv_quality_rag.py --out perf/kv_q8_rag5.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("RAG_BACKEND", "http")

from answer import ask_rag  # noqa: E402

IDS = [4, 12, 19, 21, 26]
EXPECT = {
    4: ["7%", "7"],
    12: ["7%", "5.5%"],
    19: ["三方面", "261.5"],
    21: ["无法确定"],
    26: ["无法确定"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="kv_quality_rag.json")
    ap.add_argument("--top_k", type=int, default=5)
    args = ap.parse_args()

    items = {}
    with open(ROOT / "rag_evalset_v2.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                it = json.loads(line)
                items[it["id"]] = it

    out = []
    for qid in IDS:
        it = items[qid]
        answer, results, info = ask_rag(it["q"], top_k=args.top_k)
        hit = all(k in answer for k in EXPECT[qid])
        row = {
            "id": qid,
            "type": it["type"],
            "q": it["q"],
            "answer": answer,
            "verified": info.get("verified"),
            "refused": info.get("refused"),
            "citations": info.get("citations"),
            "expect": EXPECT[qid],
            "expect_hit": hit,
        }
        out.append(row)
        print(f"\n#{qid} [{it['type']}] expect={EXPECT[qid]} hit={hit}")
        print(answer[:300])

    print(f"\n命中 {sum(r['expect_hit'] for r in out)}/{len(out)}；"
          f"可验证 {sum(1 for r in out if r['verified'])}/{len(out)}")
    with open(Path(__file__).resolve().parent / args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"已写入 {Path(__file__).resolve().parent / args.out}")


if __name__ == "__main__":
    main()
