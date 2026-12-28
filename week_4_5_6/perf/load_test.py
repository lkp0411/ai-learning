import argparse
import asyncio
import json
import math
import statistics
import time
import httpx

URL = "http://127.0.0.1:8000/query"
QUESTIONS = [
    "专家系统为什么会崩溃？",
    "2025年中国新能源汽车出口量是多少？",
    "什么是新质生产力？",
]

async def one(client,q,idx):
    start = time.perf_counter()
    r = await client.post(
        URL,
        json={"question": q, "top_k": 5, "use_rerank": False, "history": []},
        timeout=120,
    )
    end = time.perf_counter()
    return {"idx":idx,"status":r.status_code,"total":end - start}

async def run(concurrency,rounds=8):
    async with httpx.AsyncClient(timeout=120) as client:
        await one(client, QUESTIONS[0], -1)  # warmup
        tasks = [one(client, QUESTIONS[i % len(QUESTIONS)], i) for i in range(rounds)]
        results = []
        for start in range(0,len(tasks),concurrency):
            batch = tasks[start:start + concurrency]
            batch_res = await asyncio.gather(*batch)
            results.extend(batch_res)
    return results

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="把结果保存成 JSON")
    ap.add_argument("--concurrency", default="1,2,4,8", help="逗号分隔，如 1,2,4,8")
    ap.add_argument("--rounds", type=int, default=8)
    args = ap.parse_args()
    levels = [int(x) for x in args.concurrency.split(",")]

    rows = []
    for c in levels:
        t0 = time.perf_counter()
        results = await run(c, rounds=args.rounds)
        wall = time.perf_counter() - t0
        valid = [r for r in results if r["status"] == 200]
        totals = sorted(r["total"] for r in valid)
        p50 = statistics.median(totals) if totals else None
        p95 = totals[max(0, math.ceil(0.95 * len(totals)) - 1)] if totals else None
        row = {
            "concurrency": c,
            "wall_s": round(wall, 3),
            "success": f"{len(valid)}/{len(results)}",
            "total_p50_s": round(p50, 3) if p50 is not None else None,
            "total_p95_s": round(p95, 3) if p95 is not None else None,
        }
        rows.append(row)
        print(
            f"并发 {c}: wall={wall:.2f}s success={len(valid)}/{len(results)} "
            f"total_p50={p50:.2f}s total_p95={p95:.2f}s" if p50 is not None
            else f"并发 {c}: 全部失败"
        )

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
        print(f"已写入 {args.out}")

if __name__ == "__main__":
    asyncio.run(main())
