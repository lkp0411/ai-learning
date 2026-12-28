"""Day4 长上下文优化项复测：只跑 long / xlong × 并发 1 / 4。

复用 benchmark.py 的 one_request / summarize / pct / _tag，与 prompt_matrix.py 同口径：
每请求随机前缀停用前缀缓存、每档先 warmup 一次、每档 10 个请求。

用法：
    python opt_retest.py --label flash --out opt_flash.json
    python opt_retest.py --tiers long,xlong --conc 1,4 --out opt_retest.json
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx

from benchmark import one_request, summarize, URL, MODEL, _tag

BASE_DIR = Path(__file__).resolve().parent
PROMPTS_FILE = BASE_DIR / "prompts.jsonl"


async def get_prompt_tokens(client, prompt):
    """发 max_tokens=1 的非流式请求，读 usage.prompt_tokens（核对真实长度）。"""
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1,
        "temperature": 0.1,
        "stream": False,
    }
    r = await client.post(URL, json=payload, timeout=120)
    r.raise_for_status()
    return r.json().get("usage", {}).get("prompt_tokens")


async def _safe_one(client, prompt, idx):
    """单请求失败不让整批 gather 崩掉，交给 summarize 记为 failed。"""
    try:
        return await one_request(client, prompt, idx)
    except Exception as e:
        return {"idx": idx, "error": type(e).__name__, "body": str(e)[:200]}


async def run_tier(client, prompt, concurrency, rounds):
    tasks = [_safe_one(client, _tag(prompt), i) for i in range(rounds)]
    results = []
    for start in range(0, len(tasks), concurrency):
        batch = tasks[start:start + concurrency]
        results.extend(await asyncio.gather(*batch))
    return summarize(results)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", default="long,xlong", help="逗号分隔，默认 long,xlong")
    ap.add_argument("--conc", default="1,4", help="逗号分隔，默认 1,4")
    ap.add_argument("--rounds", type=int, default=10, help="每档并发请求数")
    ap.add_argument("--label", default="", help="配置名，写进 meta（如 baseline/flash/batch/ctx32k/kv_q8_0/kv_q4_0）")
    ap.add_argument("--out", default="opt_retest.json")
    args = ap.parse_args()

    tiers_wanted = [t.strip() for t in args.tiers.split(",") if t.strip()]
    concurrencies = [int(c) for c in args.conc.split(",") if c.strip()]

    with open(PROMPTS_FILE, "r", encoding="utf-8") as f:
        tiers = [json.loads(l) for l in f if l.strip()]
    tiers = [t for t in tiers if t["tier"] in tiers_wanted]

    out = {
        "meta": {
            "url": URL,
            "model": MODEL,
            "label": args.label,
            "prompts_file": str(PROMPTS_FILE),
            "tiers": tiers_wanted,
            "concurrencies": concurrencies,
            "rounds_per_concurrency": args.rounds,
            "max_tokens": 128,
            "prompt_cache_disabled_by": "random prefix (from benchmark._tag)",
        },
        "tiers": {},
    }

    async with httpx.AsyncClient(timeout=300) as client:
        try:
            r = await client.get(URL.replace("/chat/completions", "/models"), timeout=10)
            r.raise_for_status()
        except Exception as e:
            print(f"连不上 llama-server: {e}")
            print("请先在 week_4_5_6 下启动服务（RAG 长 prompt 配置）：")
            print("  deploy\\llama\\llama-server.exe -m models\\gguf\\qwen2.5-3b-instruct-q4_k_m.gguf "
                  "--host 127.0.0.1 --port 8080 -ngl 99 -c 16384 -np 4 --alias qwen2.5-3b-q4")
            raise SystemExit(1)

        for t in tiers:
            tier = t["tier"]
            prompt = t["prompt"]
            try:
                actual_ptok = await get_prompt_tokens(client, prompt)
            except Exception as e:
                print(f"[{tier}] 获取 prompt_tokens 失败: {e}")
                actual_ptok = None

            print(f"\n=== [{args.label}] 档位 {tier} (target={t['target_tokens']}, actual={actual_ptok}) ===")
            out["tiers"][tier] = {
                "target_tokens": t["target_tokens"],
                "actual_prompt_tokens": actual_ptok,
                "concurrencies": {},
            }

            await _safe_one(client, prompt, -1)  # warmup，丢弃

            for c in concurrencies:
                t0 = time.perf_counter()
                s = await run_tier(client, prompt, c, args.rounds)
                wall = time.perf_counter() - t0
                s["wall_seconds"] = wall
                s["throughput_tok_s"] = (s.get("total_tokens", 0) / wall) if wall > 0 else 0
                out["tiers"][tier]["concurrencies"][str(c)] = s
                if s.get("n", 0) > 0:
                    print(
                        f"并发 {c}: ttft_p50={s['ttft_p50']*1000:.0f}ms "
                        f"ttft_p95={s['ttft_p95']*1000:.0f}ms "
                        f"total_p95={s['total_p95']*1000:.0f}ms "
                        f"throughput={s['throughput_tok_s']:.1f} tok/s failed={s.get('failed', 0)}"
                    )
                else:
                    print(f"并发 {c}: 全部失败 (failed={s.get('failed', 0)})")

    with open(BASE_DIR / args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n已写入 {BASE_DIR / args.out}")


if __name__ == "__main__":
    asyncio.run(main())
