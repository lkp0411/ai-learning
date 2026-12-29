"""投机解码（speculative decoding）对照测试。

前置：llama-server 用 -md 挂了 0.5B draft 模型启动（16384/4 配置）。
测：短 prompt 并发 1/4、long / xlong 并发 1；结果写 spec_test.json。
基线直接取 prompt_matrix.json（同模型同配置、无 draft）。
"""
import asyncio
import json
import time
from pathlib import Path

import httpx

from benchmark import URL, MODEL
from prompt_matrix import run_tier, _safe_one

BASE_DIR = Path(__file__).resolve().parent
PROMPTS_FILE = BASE_DIR / "prompts.jsonl"
OUT = BASE_DIR / "spec_test.json"

TESTS = [("short", 1), ("short", 4), ("long", 1), ("xlong", 1)]
ROUNDS = 10


async def main():
    with open(PROMPTS_FILE, "r", encoding="utf-8") as f:
        prompts = {r["tier"]: r["prompt"] for r in
                   (json.loads(l) for l in f if l.strip())}

    out = {
        "meta": {
            "url": URL,
            "model": MODEL,
            "rounds": ROUNDS,
            "scenario": "speculative decoding: draft=Qwen2.5-0.5B-Instruct-q4_k_m, -md, 16384/4",
            "baseline_file": "prompt_matrix.json (no draft, same 16384/4 config)",
        },
        "results": {},
    }
    async with httpx.AsyncClient(timeout=300) as client:
        for tier, c in TESTS:
            prompt = prompts[tier]
            # 每档先 warmup 一次，丢弃
            await _safe_one(client, prompt, -1)
            t0 = time.perf_counter()
            s = await run_tier(client, prompt, c, rounds=ROUNDS)
            wall = time.perf_counter() - t0
            s["wall_seconds"] = wall
            s["throughput_tok_s"] = s.get("total_tokens", 0) / wall
            out["results"][f"{tier}_c{c}"] = s
            print(f"{tier:6s} 并发{c}: {s['throughput_tok_s']:6.1f} tok/s  "
                  f"ttft_p95={(s.get('ttft_p95') or 0)*1000:6.0f}ms  "
                  f"tpot={ (s.get('tpot_avg') or 0)*1000:5.1f}ms  failed={s.get('failed')}")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n已写入 {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
