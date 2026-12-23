import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from answer import ask_rag

EVALSET = ROOT / "rag_evalset.jsonl"
OUT = ROOT / "e2e_latency.json"

with open(EVALSET, "r", encoding="utf-8") as f:
    items = [json.loads(l) for l in f if l.strip()]

items = items[:10]  # 取前 10 题

rows = []
for it in items:
    ans,results,info = ask_rag(it["q"],top_k = 5,use_rerank=True)
    t = info.get("timing",{})
    rows.append({"id":it["id"],"type": it["type"], **t})
    print(
        f"[{it['id']}] total={t.get('total_ms', 0):.0f}ms "
        f"rewrite={t.get('rewrite_ms', 0):.0f} "
        f"retrieve={t.get('retrieve_ms', 0):.0f} "
        f"generate={t.get('generate_ms', 0):.0f} "
        f"verify={t.get('verify_ms', 0):.0f}"
    )
print("\n=== 平均值 ===")
for key in ["rewrite_ms", "retrieve_ms", "generate_ms", "verify_ms", "total_ms"]:
    vals = [r.get(key, 0) for r in rows]
    print(f"{key}: mean={statistics.mean(vals):.1f}ms  "
          f"p95={sorted(vals)[int(len(vals) * 0.95)]:.1f}ms")

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=2)