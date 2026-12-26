import asyncio
import argparse
import os
import random
#Python 异步编程核心，用来“同时发多个请求”wo
import json
import time
#time.perf_counter() 高精度计时
import statistics
import httpx
from pathlib import Path
import math

URL = os.environ.get("BENCH_URL", "http://127.0.0.1:8080/v1/chat/completions")
MODEL = os.environ.get("BENCH_MODEL", "qwen2.5-3b-q4")

BASE_DIR = Path(__file__).resolve().parent

#p 是 percentile 的缩写，中文叫"百分位数"，它是一个0 到 100 之间的数字，表示"我要第几百分位"。
def pct(vals,p):
    """nearest-rank 分位数，p 取 0-100。

    旧写法 sorted(vals)[int(len(vals)*0.95)] 在 n=20 时下标是 19（最大值），
    不是真正的 P95。这里用 nearest-rank：
        rank = ceil(p/100 * n)   1-based
        idx  = rank - 1          0-based
    n=20, p=95 -> rank=19, idx=18，取第二大，不是 max。
    """
    s = sorted(vals)
    if not s:
        return None
    idx = max(0, math.ceil(p / 100.0 * len(s)) - 1)
    return s[idx]

# 从 rag_evalset.jsonl 抽 10 个不同问题，避免 prompt 前缀缓存
def load_questions(path=None, n=10):
    if path is None:
        # 评测集在上一级目录（week_4_5_6/rag_evalset.jsonl），不依赖运行目录
        path = BASE_DIR.parent / "rag_evalset.jsonl"
    qs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                qs.append(json.loads(line)["q"])
    return qs[:n]

def _tag(question):
    """随机前缀：打断 llama-server 的 prompt 前缀缓存（LCP）。
    否则 20 个请求里同一问题重复出现时，第 2 次 TTFT 会被缓存压低。"""
    return f"编号{random.randint(1000,9999)}:{question}"


async def one_request(client, question, idx):
    #async def 表示这是协程函数，调用时不会立刻执行，而是返回一个协程对象，交给 asyncio.gather 一起跑。
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": question}],
        "max_tokens": 128,
        "temperature": 0.1,
        "stream": True,
    }
    start = time.perf_counter()
    first_token_time = None
    chunk_count = 0
    usage_tokens = None
    #chunk_count：流式 chunk 计数，作为 token 数的兜底。
    #usage_tokens：如果服务端在流式末尾返回 usage.completion_tokens，优先用它。

    async with client.stream("POST", URL, json=payload) as resp:
        if resp.status_code != 200:
            body = await resp.aread()
            return {"idx": idx, "error": resp.status_code,
                    "body": body.decode("utf-8", "ignore")[:200]}
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            delta = obj["choices"][0].get("delta", {})
            if delta.get("content"):
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                chunk_count += 1
            # 有些 llama.cpp 版本流式末尾带 usage
            if "usage" in obj and obj["usage"]:
                usage_tokens = obj["usage"].get("completion_tokens")

    end = time.perf_counter()
    total = end - start
    ttft = (first_token_time - start) if first_token_time else None
    tokens = usage_tokens if usage_tokens else chunk_count
    tpot = (total - ttft) / (tokens - 1) if ttft and tokens and tokens > 1 else None
    return {
        "idx": idx,
        "ttft": ttft,
        "total": total,
        "tokens": tokens,
        "tpot": tpot,
    }

async def warmup(client,questions,n=3):
    """每档并发前预热；结果丢弃，避免冷启动混进统计。"""
    for i in range(n):
        await one_request(client,questions[i % len(questions)],-1)

async def run_concurrency(concurrency, questions, rounds=20, warmup_n=3):
    # 20 次请求，轮换不同问题，并给每题加随机前缀打断 prompt 前缀缓存
    async with httpx.AsyncClient(timeout=120) as client:
        await warmup(client, questions, n=warmup_n)  # 每档并发前先预热 3 次，结果丢弃
        tasks = []
        for i in range(rounds):
            q = _tag(questions[i % len(questions)])
            tasks.append(one_request(client, q, i))
        # 按并发分批：每批 concurrency 个，批次内并发
        results = []
        for start in range(0, len(tasks), concurrency):
            batch = tasks[start:start + concurrency]
            batch_res = await asyncio.gather(*batch)
            results.extend(batch_res)
    return results
"""
def percentile(vals, q):
    线性插值百分位（与 numpy.percentile 默认算法一致）。

    旧写法 sorted(vals)[int(len*0.95)] 在 n=20 时下标是 19，取到的是最大值，
    并不是 P95。这里显式用线性插值，并单独给出 max 供对照。
    
    s = sorted(vals)
    if not s:
        return None
    k = (len(s) - 1) * q
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)
"""
def summarize(results):
    valid = [r for r in results if "error" not in r and r.get("ttft") is not None]
    failed = [r for r in results if "error" in r or r.get("ttft") is None]
    if not valid:
        return {"success": 0, "failed": len(failed)}
    ttfts = [r["ttft"] for r in valid]
    totals = [r["total"] for r in valid]
    tps = [r["tpot"] for r in valid if r.get("tpot")]
    total_tokens = sum(r["tokens"] for r in valid)
    return {
        "n": len(valid),
        "success": len(valid),
        "failed": len(failed),
        "ttft_p50": pct(ttfts, 50),
        "ttft_p95": pct(ttfts, 95),
        "ttft_p99": pct(ttfts, 99),
        "ttft_max": max(ttfts),
        "total_p50": pct(totals, 50),
        "total_p95": pct(totals, 95),
        "total_p99": pct(totals, 99),
        "total_max": max(totals),
        "tpot_avg": statistics.mean(tps) if tps else None,
        "total_tokens": total_tokens,
    }

async def main(out_path: str):
    questions = load_questions()
    summary_all = {
        "meta": {
            "url": URL,
            "model": MODEL,
            "quantile_method": "nearest-rank",
            "warmup_per_concurrency": 3,
            "rounds_per_concurrency": 20,
            "max_tokens": 128,
            "prompt_cache_disabled_by": "random prefix",
            "concurrencies": [1, 2, 4, 8],
        },
        "results": {},
    }
    for c in [1, 2, 4, 8]:
        print(f"\n=== 并发 {c} ===")
        t0 = time.perf_counter()
        results = await run_concurrency(c, questions, rounds=20)
        wall = time.perf_counter() - t0
        s = summarize(results)
        s["wall_seconds"] = wall
        s["throughput_tok_s"] = s.get("total_tokens", 0) / wall
        summary_all["results"][str(c)] = s
        print(json.dumps(s, ensure_ascii=False, indent=2))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary_all, f, ensure_ascii=False, indent=2)
    print(f"\n已写入 {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(BASE_DIR / "baseline.json"))
    args = ap.parse_args()
    asyncio.run(main(args.out))