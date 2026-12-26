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

# 正式测 10 题前先 warmup 一次（结果丢弃），让 BGE/reranker 完成首次初始化
ask_rag("预热一下，随便问个问题", top_k=5, use_rerank=True)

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
def percentile(vals, q):
    """线性插值百分位（与 numpy.percentile 默认算法一致）。n=10 下这也是 max，故同时打印 max。"""
    s = sorted(vals)
    if not s:
        return 0.0
    k = (len(s) - 1) * q
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)

print("\n=== 平均值 ===")
for key in ["rewrite_ms", "retrieve_ms", "generate_ms", "verify_ms", "total_ms"]:
    vals = [r.get(key, 0) for r in rows]
    print(f"{key}: mean={statistics.mean(vals):.1f}ms  "
          f"p95={percentile(vals, 0.95):.1f}ms  p99={percentile(vals, 0.99):.1f}ms  "
          f"max={max(vals):.1f}ms")

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=2)