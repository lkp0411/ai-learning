"""Day 6: llama.cpp 参数扫描脚本。

对每组参数：启动 llama-server -> 等可服务 -> 记录启动耗时/显存 -> warmup
-> 调 benchmaek.py 跑并发 1/2/4/8 -> 停止服务 -> 存 bench_<组>.json。

用法:
    python deploy/scan_params.py            # 跑全部组 A-F
    python deploy/scan_params.py A B C D    # 只跑指定组
    python deploy/scan_params.py A --dry    # 只打印命令
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent          # week_4_5_6
DEPLOY = Path(__file__).resolve().parent               # week_4_5_6/deploy
LLAMA = DEPLOY / "llama" / "llama-server.exe"
GGUF = ROOT / "models" / "gguf" / "qwen2.5-3b-instruct-q4_k_m.gguf"
ALIAS = "qwen2.5-3b-q4"
MODEL_URL = "http://127.0.0.1:8080/v1/models"

# 固定不变：模型 Q4_K_M、-ngl 99、benchmaek 的 10 题 / max_tokens=128
BASE = [str(LLAMA), "-m", str(GGUF), "--host", "127.0.0.1", "--port", "8080",
        "-ngl", "99", "--alias", ALIAS]

GROUPS = {
    "A": ("-c 4096 -np 4", ["-c", "4096", "-np", "4"]),
    "B": ("-c 4096 -np 8", ["-c", "4096", "-np", "8"]),
    "C": ("-c 8192 -np 4", ["-c", "8192", "-np", "4"]),
    "D": ("-c 4096 -np 2", ["-c", "4096", "-np", "2"]),
    "E": ("-c 4096 -np 4 -b 512 -ub 512", ["-c", "4096", "-np", "4", "-b", "512", "-ub", "512"]),
    "F": ("-c 4096 -np 4 --flash-attn on", ["-c", "4096", "-np", "4", "--flash-attn", "on"]),
}


def vram_used_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            timeout=10, text=True)
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def wait_ready(proc, timeout=120):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            return None
        try:
            r = httpx.get(MODEL_URL, timeout=2)
            if r.status_code == 200:
                return time.perf_counter() - t0
        except Exception:
            pass
        time.sleep(0.2)
    return None


def warmup():
    try:
        httpx.post("http://127.0.0.1:8080/v1/chat/completions",
                   json={"model": ALIAS, "messages": [{"role": "user", "content": "你好"}],
                         "max_tokens": 8, "temperature": 0.1}, timeout=60)
    except Exception:
        pass


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
            proc.wait(timeout=10)
    # 保险：清掉可能残留的 server
    subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"],
                   capture_output=True, timeout=15)


def run_group(key, dry=False):
    label, args = GROUPS[key]
    cmd = BASE + args
    print(f"\n===== 组 {key}: {label} =====")
    if dry:
        print(" ".join(cmd))
        return None

    log = open(DEPLOY / f"server_{key}.log", "w", encoding="utf-8", errors="replace")
    proc = None
    try:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        print("启动中...", end="", flush=True)
        startup = None
        # 轮询；一旦可服务立即记下（含模型加载）
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 120:
            if proc.poll() is not None:
                break
            try:
                if httpx.get(MODEL_URL, timeout=2).status_code == 200:
                    startup = time.perf_counter() - t0
                    break
            except Exception:
                pass
            time.sleep(0.2)
        if startup is None:
            print(" 启动失败，日志尾部：")
            print(Path(DEPLOY / f"server_{key}.log").read_text(encoding="utf-8", errors="replace")[-1500:])
            return {"group": key, "config": label, "error": "server failed to start"}
        print(f" 可服务，用时 {startup:.2f}s")

        warmup()
        vram = vram_used_mib()
        print(f" 显存占用: {vram} MiB")

        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["BENCH_MODEL"] = ALIAS
        r = subprocess.run([sys.executable, str(DEPLOY / "benchmaek.py")],
                           cwd=str(DEPLOY), env=env, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=600)
        if r.returncode != 0:
            print(" benchmaek 失败:", r.stdout[-800:], r.stderr[-800:])
            return {"group": key, "config": label, "error": f"bench failed rc={r.returncode}"}

        result = json.loads((DEPLOY / "bench_result.json").read_text(encoding="utf-8"))
        (DEPLOY / f"bench_{key}.json").write_text(
            json.dumps({"group": key, "config": label, "startup_s": startup,
                        "vram_mib": vram, "results": result},
                       ensure_ascii=False, indent=2), encoding="utf-8")
        print(f" 并发吞吐: " + " / ".join(
            f"{c}: {result[c]['throughput_tok_s']:.1f}" for c in ["1", "2", "4", "8"]
            if c in result) + " tok/s")
        return {"group": key, "config": label, "startup_s": startup,
                "vram_mib": vram, "throughput": {c: result[c]["throughput_tok_s"] for c in result},
                "total_p95": {c: result[c]["total_p95"] for c in result}}
    finally:
        if proc is not None:
            stop(proc)
        log.close()


def main():
    keys = [a for a in sys.argv[1:] if a in GROUPS] or list(GROUPS)
    dry = "--dry" in sys.argv
    summary = {}
    for k in keys:
        summary[k] = run_group(k, dry=dry)
    if not dry:
        out = DEPLOY / "scan_results.json"
        old = {}
        if out.exists():
            old = json.loads(out.read_text(encoding="utf-8"))
        old.update({k: v for k, v in summary.items() if v})
        out.write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n已写入", out)


if __name__ == "__main__":
    main()
