import asyncio
import json
import random
import statistics
import time
from pathlib import Path

import httpx

from benchmark import one_request, pct, URL, MODEL

BASE_DIR = Path(__file__).resolve().parent
PROMPTS_FILE = BASE_DIR / "prompts.jsonl"
OUT = BASE_DIR / "mixed_load.json"

DIST = {"short": 40, "medium": 30, "long": 20, "xlong": 10}


async def safe_one(client,prompt,idx,tier):
    try:
        r = await one_request(client,prompt,idx)
        r["tier"] = tier
        return r
    except Exception as e:
        return {"idx":idx,"tier":tier,"error":type(e).__name__,"body":str(e)[:200]}


async def run(client,prompts,concurrency,total=100):
    #warmup
    for i in range(3):
        await safe_one(client,prompts[i % len(prompts)][1],-1,"warmup")

    # 按比例构造请求列表
    items = []
    for tier,weight in DIST.items():
        items += [tier] * weight
    random.shuffle(items)

    tasks = []
    for i in range(total):
        tier = items[i % len(items)]
        prompt = next(p for t,p in prompts if t == tier)
        tasks.append(safe_one(client,prompt,i,tier))

    results = []
    t0 = time.perf_counter()
    for start in range(0,len(tasks),concurrency):
        batch = tasks[start:start + concurrency]
        res = await asyncio.gather(*batch)
        results.extend(res)
    wall = time.perf_counter() - t0
    return results,wall

def summarize(results,wall):
    valid = [r for r in results if "error" not in r and r.get("ttft") is not None]
    failed = len(results) - len(valid)
    ttft = [r["ttft"] for r in valid]
    totals = [r["total"] for r in valid]
    tokens = sum(r.get("tokens", 0) for r in valid)
    out = {
        "n": len(valid),
        "failed": failed,
        "wall_seconds": wall,
        "throughput_tok_s": tokens / wall if wall > 0 else 0,
        "ttft_p50": pct(ttft, 50),
        "ttft_p95": pct(ttft, 95),
        "ttft_p99": pct(ttft, 99),
        "total_p50": pct(totals, 50),
        "total_p95": pct(totals, 95),
        "total_p99": pct(totals, 99),
    }
    # 分档 TTFT P95
    for tier in DIST:
        vals = [r["ttft"] for r in valid if r.get("tier") == tier]
        out[f"{tier}_ttft_p95"] = pct(vals, 95) if vals else None
    return out

async def main():
    with open(PROMPTS_FILE, "r", encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    prompts = [(r["tier"], r["prompt"]) for r in rows]

    out = {"meta": {"url": URL, "model": MODEL, "dist": DIST, "total": 100, "quantile_method": "nearest-rank", "prompt_cache_disabled_by": "random prefix"}, "results": {}}

    async with httpx.AsyncClient(timeout=300) as client:
        for c in [4, 8]:
            print(f"\n=== 混合负载 并发 {c} ===")
            results, wall = await run(client, prompts, c, total=100)
            s = summarize(results, wall)
            out["results"][str(c)] = s
            print(json.dumps(s, ensure_ascii=False, indent=2))

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n已写入 {OUT}")


if __name__ == "__main__":
    asyncio.run(main())