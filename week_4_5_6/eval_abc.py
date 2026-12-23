"""A/B/C 对比实验：B = 新 Prompt + 代码拦截；C = B + Rerank。

A 组（基线）直接用 Day 5 的 eval_manual.csv，不重跑。

用法：
    python eval_abc.py --group B
    python eval_abc.py --group C

产出：eval_B.csv / eval_C.csv（Excel 打开），以及对应的 *_raw.jsonl
"""
import argparse
import csv
import json
import re
import time

from answer import ask_rag

CSV_FIELDS = [
    "id", "type", "question", "gold_chunk_ids", "retrieved_chunk_ids",
    "vec_top1", "raw_refused", "final_refused", "intercepts",
    "raw_citations", "valid_citation", "answer", "耗时s",
]


def positions_of_gold(gold_ids, retrieved_ids):
    return [retrieved_ids.index(g) + 1 for g in gold_ids if g in retrieved_ids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=["B", "C"])
    ap.add_argument("--top_k", type=int, default=5)
    args = ap.parse_args()
    use_rerank = args.group == "C"

    items = [json.loads(l) for l in open("rag_evalset.jsonl", encoding="utf-8") if l.strip()]
    rows, raw = [], []
    t_all = time.time()

    for n, it in enumerate(items, 1):
        t0 = time.time()
        answer, results, info = ask_rag(it["q"], top_k=args.top_k, use_rerank=use_rerank)
        cost = time.time() - t0

        retrieved = [r["chunk_id"] for r in results]
        pos = positions_of_gold(it["gold_chunk_ids"], retrieved)
        gold_all = len(pos) == len(it["gold_chunk_ids"]) if it["gold_chunk_ids"] else None

        rows.append({
            "id": it["id"],
            "type": it["type"],
            "question": it["q"],
            "gold_chunk_ids": ",".join(map(str, it["gold_chunk_ids"])) or "-",
            "retrieved_chunk_ids": ",".join(map(str, retrieved)),
            "vec_top1": f"{info['top_score']:.4f}",
            "raw_refused": "是" if "无法确定" in info["raw_answer"] else "否",
            "final_refused": "是" if info["refused"] else "否",
            "intercepts": ",".join(info["intercepts"]) or "-",
            "raw_citations": ",".join(map(str, info["citations"])) or "-",
            "valid_citation": "是" if info["valid_citation"] else "否",
            "answer": answer.replace("\n", " ").strip(),
            "耗时s": f"{cost:.1f}",
        })
        raw.append({**it, "answer": answer, "raw_answer": info["raw_answer"],
                    "results": [{"chunk_id": r["chunk_id"], "source": r["source"],
                                 "score": r["score"], "vec_score": r.get("vec_score"), "text": r["text"]}
                                for r in results]})
        print(f"[{n}/{len(items)}] {it['id']:2d} {it['type']:9s} {cost:4.1f}s "
              f"refused={info['refused']} cites={info['citations']} {info['intercepts']}", flush=True)

    out_csv = f"eval_{args.group}.csv"
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    with open(f"eval_{args.group}_raw.jsonl", "w", encoding="utf-8") as f:
        for r in raw:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---------- 汇总 ----------
    print("\n" + "=" * 64)
    print(f"组别 {args.group}（{'B: 新Prompt+拦截' if args.group == 'B' else 'C: B+Rerank'}）")
    for t in ("single", "multi"):
        sub = [r for r in rows if r["type"] == t]
        if not sub:
            continue
        r1 = sum(1 for r in sub if r["gold_chunk_ids"] != "-" and
                 all(int(g) in [int(x) for x in r["retrieved_chunk_ids"].split(",")][:1]
                     for g in r["gold_chunk_ids"].split(",")))
        r3 = sum(1 for r in sub if r["gold_chunk_ids"] != "-" and
                 all(int(g) in [int(x) for x in r["retrieved_chunk_ids"].split(",")][:3]
                     for g in r["gold_chunk_ids"].split(",")))
        print(f"  {t:6s} n={len(sub)}  Recall@1={r1}/{len(sub)}  Recall@3={r3}/{len(sub)}")

    na = [r for r in rows if r["type"] == "no_answer"]
    raw_ref = sum(1 for r in na if r["raw_refused"] == "是")
    fin_ref = sum(1 for r in na if r["final_refused"] == "是")
    print(f"  no_answer 最终拒答 {fin_ref}/{len(na)}（模型自己拒答 {raw_ref}/{len(na)}，"
          f"代码拦截补 {fin_ref - raw_ref}）")

    answerable = [r for r in rows if r["type"] != "no_answer"]
    cited = sum(1 for r in answerable if r["raw_citations"] != "-")
    no_cite_intercept = sum(1 for r in answerable if "no_citation" in r["intercepts"])
    print(f"  可答题引用率（模型原始输出）: {cited}/{len(answerable)}；"
          f"其中因无引用被打标: {no_cite_intercept}")
    print(f"总耗时 {time.time() - t_all:.0f}s -> {out_csv}")


if __name__ == "__main__":
    main()
