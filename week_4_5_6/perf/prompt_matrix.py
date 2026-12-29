"""prompt 长度 × 并发矩阵：4 档 prompt × 并发 1/2/4/8。

复用 benchmark.py 的 one_request / summarize / pct，不重复造轮子。
"""
import asyncio
import json
import time
from pathlib import Path

import httpx

from benchmark import one_request, summarize, URL, MODEL, _tag

BASE_DIR = Path(__file__).resolve().parent
PROMPTS_FILE = BASE_DIR / "prompts.jsonl"
OUT = BASE_DIR / "prompt_matrix.json"

CONCURRENCIES = [1, 2, 4, 8]
ROUNDS = 10

async def get_prompt_tokens(client,prompt):
    """
    发一个 max_tokens=1 的非流式请求，读 usage.prompt_tokens。
    用来核对 4 档 prompt 的真实 token 数（不是估算值）。
    """
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1,
        "temperature": 0.1,
        "stream": False,
    }
    r = await client.post(URL,json=payload,timeout=60)
    r.raise_for_status()
    return r.json().get("usage",{}).get("prompt_tokens")

async def _safe_one(client, prompt, idx):
    """包一层：单个请求失败（400/连接异常）不让整批 gather 崩掉，交给 summarize 记为 failed。"""
    try:
        return await one_request(client, prompt, idx)
    except Exception as e:
        return {"idx": idx, "error": type(e).__name__, "body": str(e)[:200]}

async def run_tier(client,prompt,concurrency,rounds=ROUNDS):
    """一档 prompt × 一个并发：按批并发，返回 summarize 结果。
    每次请求都加随机前缀，否则同一 prompt 重复 10 次会被 llama-server 前缀缓存命中，
    TTFT/吞吐会虚高（meta 里的 prompt_cache_disabled_by 才名副其实）。"""
    tasks = [_safe_one(client, _tag(prompt), i) for i in range(rounds)]
    results = []
    for start in range(0,len(tasks),concurrency):
        batch = tasks[start:start + concurrency]
        batch_res = await asyncio.gather(*batch)
        results.extend(batch_res)
    return summarize(results)

async def main():
    with open(PROMPTS_FILE,"r",encoding="utf-8") as f:
        tiers = [json.loads(l) for l in f if l.strip()]

    matrix = {
        "meta": {
            "url": URL,
            "model": MODEL,
            "prompts_file": str(PROMPTS_FILE),
            "rounds_per_concurrency": ROUNDS,
            "concurrencies": CONCURRENCIES,
            "max_tokens": 128,
            "quantile_method": "nearest-rank",
            "prompt_cache_disabled_by": "random prefix (from benchmark.one_request)",
            "note": "actual_prompt_tokens 是不加随机前缀的原始长度；实际请求会多约 8 token 的 tag",
        },
        "tiers":{},
    }
    async with httpx.AsyncClient(timeout=300) as client:
        # 先探活，给出比 httpx.ConnectError 更明确的提示
        try:
            r = await client.get(URL.replace("/chat/completions", "/models"), timeout=10)
            r.raise_for_status()
        except Exception as e:
            print(f"连不上 llama-server: {e}")
            print(f"请先在 week_4_5_6 下启动服务（RAG 长 prompt 配置）：")
            print("  deploy\\llama\\llama-server.exe -m models\\gguf\\qwen2.5-3b-instruct-q4_k_m.gguf "
                  "--host 127.0.0.1 --port 8080 -ngl 99 -c 16384 -np 4 --alias qwen2.5-3b-q4")
            return

        for t in tiers:
            tier = t["tier"]
            prompt = t["prompt"]

            # 1) 真实 prompt_tokens
            try:
                actual_ptok = await get_prompt_tokens(client,prompt)
            except Exception as e:
                print(f"[{tier}] 获取 prompt_tokens 失败: {e}")
                actual_ptok = None

            print(f"\n=== 档位 {tier} (target={t['target_tokens']}, actual={actual_ptok}) ===")
            matrix["tiers"][tier] = {
                "target_tokens": t["target_tokens"],
                "actual_prompt_tokens": actual_ptok,
                "concurrencies": {},
            }

            # 2) 每档先 warmup 1 次，丢弃
            await _safe_one(client, prompt, -1)

            # 3) 并发 1/2/4/8
            for c in CONCURRENCIES:
                t0 = time.perf_counter()
                s = await run_tier(client,prompt,c)
                wall = time.perf_counter() - t0
                s["wall_seconds"] = wall
                s["throughput_tok_s"] = (
                    s.get("total_tokens", 0) / wall if wall > 0 else 0
                )
                matrix["tiers"][tier]["concurrencies"][str(c)] = s

                if s.get("n", 0) > 0:
                    print(
                        f"并发 {c}: ttft_p50={s['ttft_p50']*1000:.0f}ms "
                        f"ttft_p95={s['ttft_p95']*1000:.0f}ms "
                        f"total_p50={s['total_p50']*1000:.0f}ms "
                        f"failed={s.get('failed', 0)}"
                    )
                else:
                    print(f"并发 {c}: 全部失败 (failed={s.get('failed', 0)})")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(matrix, f, ensure_ascii=False, indent=2)
    print(f"\n已写入 {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
