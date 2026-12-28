"""perf/profile_rag.py — RAG 链路分段计时 + 可选 cProfile。

用法（在 week_4_5_6 下）：
    $env:RAG_BACKEND="http"; $env:LLAMA_ALIAS="qwen2.5-3b-q4"
    python perf/profile_rag.py
    python perf/profile_rag.py --no_rerank      # 关掉 rerank 再测
    python perf/profile_rag.py --cprofile       # 额外跑 cProfile 热点
"""
import argparse
import cProfile
import io
import json
import math
import pstats
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from retrieve import retrieve
from answer import generate_text, REFUSAL, _build_context
from verify import check_groundedness

EVALSET = ROOT / "rag_evalset.jsonl"
OUT = Path(__file__).resolve().parent / "profile_rag.json"

SYSTEM_PROMPT = "你是一个严谨的文档问答助手，你必须按指定的 JSON 格式输出结果。"


def build_msgs(query, results):
    """与 answer.py 的 ask_rag 保持一致的 prompt 构造，保证 generate 口径可比。"""
    context = _build_context(results)
    user_content = f"""请严格根据以下资料回答我的问题，并输出 JSON 对象。

【资料】
{context}

【强制规则】
1. 资料能回答时必须回答，禁止拒答。
2. 资料完全无法回答时，answer 字段输出：“{REFUSAL}”，used 字段输出空列表 []。
3. 禁止使用资料以外的知识。
4. 不要在输出中包含 ```json 等 Markdown 符号，直接输出大括号 {{ 开头。

【JSON 格式要求】
{{
  "answer": "你的回答内容，引用资料时请在句末加上 [编号]。",
  "used": [1, 2]
}}

问题：{query}
输出："""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_json_safe(raw):
    """从模型输出里抠 JSON；失败返回 None。"""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except Exception:
        return None


def profile_one(question,top_k=5,use_rerank=True):
    t0 = time.perf_counter()

    # 1. retrieve（含 encode / faiss / rerank 细分）
    results,r_timing = retrieve(
        question,top_k=top_k,use_rerank=use_rerank,return_timing=True
    )
    t1 = time.perf_counter()

    # 2. 拼 prompt
    msgs = build_msgs(question, results)
    t2 = time.perf_counter()

    # 3. 生成
    raw_answer = generate_text(msgs, max_tokens=300, temperature=0.1)
    t3 = time.perf_counter()

    # 4. 解析 + verify
    data = parse_json_safe(raw_answer)
    answer = data.get("answer","") if data else raw_answer
    used_ids = data.get("used",[]) if data else []
    unsupported = []
    if data and "无法确定" not in answer:
        unsupported = check_groundedness(answer, used_ids, results)
    t4 = time.perf_counter()

    return {
        "encode_ms": r_timing["encode_ms"],
        "faiss_ms": r_timing["faiss_ms"],
        "rerank_ms": r_timing["rerank_ms"],
        "retrieve_total_ms": r_timing["total_ms"],
        "build_msgs_ms": (t2 - t1) * 1000,
        "generate_ms": (t3 - t2) * 1000,
        "verify_ms": (t4 - t3) * 1000,
        "e2e_ms": (t4 - t0) * 1000,
        "answer_len": len(answer),
        "unsupported_count": len(unsupported),
    }

def pct_rank(vals,p):
    s = sorted(vals)
    if not s:
        return 0.0
    idx = max(0, math.ceil(p / 100 * len(s)) - 1)
    return s[idx]

def summarize(rows):
    keys = [
        "encode_ms", "faiss_ms", "rerank_ms", "retrieve_total_ms",
        "build_msgs_ms", "generate_ms", "verify_ms", "e2e_ms",
    ]
    out = {}
    for k in keys:
        vals = [r[k] for r in rows]
        out[k] = {
            "mean": statistics.mean(vals) if vals else 0.0,
            "p50": statistics.median(vals) if vals else 0.0,
            "p95": pct_rank(vals, 95),
            "max": max(vals) if vals else 0.0,
        }
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--no_rerank", action="store_true")
    ap.add_argument("--cprofile", action="store_true")
    args = ap.parse_args()

    with open(EVALSET, "r", encoding="utf-8") as f:
        items = [json.loads(l) for l in f if l.strip()][: args.n]

    if not items:
        raise SystemExit("rag_evalset.jsonl 为空")

    use_rerank = not args.no_rerank

    # warmup：BGE / reranker / llama-server 首次冷启动，丢弃
    print("warmup（丢弃结果）...")
    profile_one(items[0]["q"], top_k=args.top_k, use_rerank=use_rerank)

    rows = []
    for it in items:
        row = profile_one(it["q"], top_k=args.top_k, use_rerank=use_rerank)
        row["id"] = it["id"]
        row["type"] = it.get("type")
        rows.append(row)
        print(
            f"#{it['id']:2d} e2e={row['e2e_ms']:7.1f}  "
            f"enc={row['encode_ms']:5.1f}  faiss={row['faiss_ms']:4.1f}  "
            f"rerank={row['rerank_ms']:6.1f}  gen={row['generate_ms']:6.1f}  "
            f"ver={row['verify_ms']:4.1f}  unsup={row['unsupported_count']}"
        )

    summary = summarize(rows)
    print("\n=== 均值 / P50 / P95 / max (ms) ===")
    for k, v in summary.items():
        print(
            f"{k:20s} mean={v['mean']:7.1f}  p50={v['p50']:7.1f}  "
            f"p95={v['p95']:7.1f}  max={v['max']:7.1f}"
        )

    total_mean = summary["e2e_ms"]["mean"]
    if total_mean > 0:
        print("\n=== 占 e2e 比例 ===")
        for k in ["encode_ms", "faiss_ms", "rerank_ms", "generate_ms", "verify_ms"]:
            print(f"{k:20s} {summary[k]['mean'] / total_mean * 100:5.1f}%")

    out_obj = {
        "config": {
            "n": args.n,
            "top_k": args.top_k,
            "use_rerank": use_rerank,
        },
        "summary": summary,
        "rows": rows,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)
    print(f"\n已写入 {OUT}")

    if args.cprofile:
        print("\n=== cProfile (前 5 题，按 cumulative 排序) ===")
        pr = cProfile.Profile()
        pr.enable()
        for it in items[:5]:
            profile_one(it["q"], top_k=args.top_k, use_rerank=use_rerank)
        pr.disable()
        s = io.StringIO()
        ps = pstats.Stats(pr, stream=s).sort_stats("cumulative")
        ps.print_stats(20)
        print(s.getvalue())


if __name__ == "__main__":
    main()