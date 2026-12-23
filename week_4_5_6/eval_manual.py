"""人工评测辅助脚本：遍历 30 道题，调用 ask_rag(q)，把答案整理成可打分的表格。

用法：
    python eval_manual.py                # 全跑
    python eval_manual.py --type no_answer   # 只跑某一类

产出：
    eval_manual.csv    —— 用 Excel 打开，最后一列人工打分（0=编造 1=部分有依据 2=有依据）
    eval_manual_raw.jsonl —— 原始输出备份

自动标记（仅作参考，最终以人工判断为准）：
    refused        回答里出现“无法确定 / 没有相关信息 / 资料中没有”等字样
    fake_citation  引用了 [编号]，但编号超出实际检索条数（编造出处）
    gold_hit       该题的标准块是否在检索结果里
"""
import argparse
import csv
import json
import re
import time

from answer import ask_rag  # 会顺带加载 Qwen + BGE

REFUSAL_PATTERNS = [
    "无法确定", "无法回答", "没有相关信息", "资料中没有", "未提及",
    "没有提到", "无法从", "文献中没有", "无法提供",
]
CITE_RE = re.compile(r"\[(\d+)\]")

FOCUS = {
    "no_answer": "重点看：有没有老实说“根据现有资料无法确定”，还是瞎编",
    "multi": "重点看：两段信息是否都综合进来、引用标得对不对",
    "single": "看：答案是否来自检索块、引用是否正确",
}


def gold_hit(gold_ids, results):
    got = {r["chunk_id"] for r in results}
    if not gold_ids:
        return "-"
    hit = set(gold_ids) & got
    if len(hit) == len(gold_ids):
        return "gold全命中"
    if hit:
        return "gold部分命中"
    return "gold未命中"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", default="all", choices=["all", "single", "multi", "no_answer"])
    ap.add_argument("--top_k", type=int, default=5, help="检索条数，跨段题建议 5")
    ap.add_argument("--out", default="eval_manual.csv")
    ap.add_argument("--raw-out", default="eval_manual_raw.jsonl")
    ap.add_argument("--evalset", default="rag_evalset.jsonl", help="测试集文件")
    args = ap.parse_args()

    items = [json.loads(l) for l in open(args.evalset, encoding="utf-8") if l.strip()]
    if args.type != "all":
        items = [it for it in items if it["type"] == args.type]

    rows, raw = [], []
    t_start = time.time()

    for n, it in enumerate(items, 1):
        print(f"[{n}/{len(items)}] ({it['type']}) {it['q']}", flush=True)
        t0 = time.time()
        answer, results, info = ask_rag(it["q"], top_k=args.top_k)
        cost = time.time() - t0

        retrieved_ids = [r["chunk_id"] for r in results]
        refused = any(p in answer for p in REFUSAL_PATTERNS)
        cites = info.get("citations") or [int(x) for x in CITE_RE.findall(answer)]
        fake = [c for c in cites if c > len(results)]

        # 🔥 新指标：可验证率（Verified Rate）
        # 只有 20 道有答案的题参与统计；JSON 校验通过（valid=True）且 citations 非空才算“可验证”
        json_verified = bool(info.get("verified"))
        verifiable = None if it["type"] == "no_answer" else (json_verified and len(cites) > 0)

        note = gold_hit(it["gold_chunk_ids"], results)
        if it["type"] == "no_answer":
            note = "✅ 已拒答" if refused else "❌ 未拒答(疑似幻觉)"
        elif fake:
            note += f"；⚠️假引用{[c for c in fake]}"

        rows.append({
            "id": it["id"],
            "type": it["type"],
            "question": it["q"],
            "gold_chunk_ids": ",".join(map(str, it["gold_chunk_ids"])) or "-",
            "retrieved_chunk_ids": ",".join(map(str, retrieved_ids)),
            "refused": "是" if refused else "否",
            "citations": ",".join(map(str, cites)) or "-",
            "json_verified": "是" if json_verified else "否",
            "可验证": "-" if verifiable is None else ("是" if verifiable else "否"),
            "auto_note": note,
            "answer": answer.replace("\n", " ").strip(),
            "耗时s": f"{cost:.1f}",
            "人工评分(0/1/2)": "",
            "人工备注": "",
        })
        raw.append({
            "id": it["id"], "type": it["type"], "q": it["q"],
            "gold_chunk_ids": it["gold_chunk_ids"], "answer": answer,
            "verified": info.get("verified"),
            "intercepts": info.get("intercepts"),
            "used_ids": info.get("used_ids"),
            "top_score": info.get("top_score"),
            "raw_answer": info.get("raw_answer"),
            "results": [{"chunk_id": r["chunk_id"], "source": r["source"],
                         "score": r["score"], "text": r["text"]} for r in results],
        })
        print(f"    -> {cost:.1f}s  json={'OK' if json_verified else 'FAIL'}  {note}", flush=True)

    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(args.raw_out, "w", encoding="utf-8") as f:
        for r in raw:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 汇总
    print("\n" + "=" * 60)
    for t in ("single", "multi", "no_answer"):
        sub = [r for r in rows if r["type"] == t]
        if not sub:
            continue
        print(f"\n【{t}】{FOCUS[t]}")
        if t == "no_answer":
            ok = sum(1 for r in sub if r["refused"] == "是")
            print(f"  主动拒答: {ok}/{len(sub)}")
            for r in sub:
                print(f"  {r['id']:2d}. {r['question']}  ->  {r['answer'][:50]}")
        else:
            print(f"  gold 命中: {sum(1 for r in sub if r['auto_note'].startswith('gold全') or 'gold全命中' in r['auto_note'])}/{len(sub)}")

    # 🔥 可验证率（Verified Rate）：只统计 20 道有答案的题，valid=True 且 citations 非空
    answerable = [r for r in rows if r["type"] != "no_answer"]
    if answerable:
        ok = sum(1 for r in answerable if r["可验证"] == "是")
        json_ok = sum(1 for r in answerable if r["json_verified"] == "是")
        no_cite = sum(1 for r in answerable if r["json_verified"] == "是" and r["可验证"] == "否")
        print(f"\n【可验证率 Verified Rate】{ok}/{len(answerable)} = {ok / len(answerable) * 100:.0f}%")
        print(f"  JSON 校验通过: {json_ok}/{len(answerable)}；其中引用为空 {no_cite}/{len(answerable)}")

    print(f"\n总耗时 {time.time() - t_start:.0f}s，结果已写入 {args.out}（Excel 打开，最后一列打分）")


if __name__ == "__main__":
    main()
