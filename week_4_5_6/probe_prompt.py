import json
from answer import ask_rag

items = {it["id"]: it for it in (json.loads(l) for l in open("rag_evalset.jsonl", encoding="utf-8") if l.strip())}
for qid in (1, 4, 12, 19, 21, 26):
    it = items[qid]
    ans, res, info = ask_rag(it["q"], top_k=5)
    print(f"#{qid} [{it['type']}] vec={info['top_score']:.3f} refused={info['refused']} int={info['intercepts']}")
    print(f"  Q: {it['q']}")
    print(f"  A: {ans[:160]}\n")
