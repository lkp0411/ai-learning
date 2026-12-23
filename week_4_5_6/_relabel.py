# -*- coding: utf-8 -*-
import json, os, re

base = r"C:\Users\27200\Documents\deepseek-harness\default-workspace\python-demo\learning\week_4_5_6"

def load_meta(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

old_meta = load_meta(os.path.join(base, "index_33chunks", "metadata.jsonl"))
new_meta = load_meta(os.path.join(base, "index", "metadata.jsonl"))
items = [json.loads(l) for l in open(os.path.join(base, "rag_evalset.jsonl"), encoding="utf-8") if l.strip()]

def norm(s):
    return re.sub(r"\s+", "", s)

def shingles(s, n=12):
    s = norm(s)
    return {s[i:i+n] for i in range(max(0, len(s) - n + 1))}

new_sh = [(m["chunk_id"], shingles(m["text"]), norm(m["text"])) for m in new_meta]
# index shingles for speed
from collections import defaultdict
inv = defaultdict(list)
for cid, sh, _ in new_sh:
    for g in sh:
        inv[g].append(cid)

results = []
changed = 0
for it in items:
    new_ids = []
    notes = []
    for oid in it.get("gold_chunk_ids", []):
        otext = old_meta[oid]["text"]
        sh = shingles(otext)
        score = defaultdict(int)
        for g in sh:
            for cid in set(inv.get(g, [])):
                score[cid] += 1
        cands = sorted(score.items(), key=lambda x: -x[1])[:6]
        cands = [(cid, round(c / max(1, len(sh)), 3)) for cid, c in cands]
        good = [cid for cid, c in cands if c >= 0.4]
        notes.append({"old": oid, "old_src": old_meta[oid]["source"], "old_text": otext[:60],
                      "cands": cands})
        new_ids.extend(good if good else [cands[0][0] if cands else -1])
    new_ids = sorted(dict.fromkeys(new_ids))
    if new_ids != it.get("gold_chunk_ids"):
        changed += 1
    it2 = dict(it)
    it2["gold_chunk_ids"] = new_ids
    it2["gold_old"] = it.get("gold_chunk_ids", [])
    results.append(it2)

len_ok = all(0 <= i < len(new_meta) for r in results for i in r["gold_chunk_ids"])
print("questions", len(results), "changed", changed, "all_valid", len_ok, "new_chunks", len(new_meta))

with open(os.path.join(base, "rag_evalset_v2.jsonl"), "w", encoding="utf-8") as f:
    for r in results:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# report mapping with previews
for it, notes in zip(results, []):
    pass

# print a compact mapping report for review
for r in results:
    previews = []
    for nid in r["gold_chunk_ids"]:
        if 0 <= nid < len(new_meta):
            previews.append(f"{nid}:{new_meta[nid]['source'][:22]}:{norm(new_meta[nid]['text'])[:28]}")
    print(f"#{r['id']} {r['type']} old={r['gold_old']} -> new={r['gold_chunk_ids']} | {' || '.join(previews)}")
