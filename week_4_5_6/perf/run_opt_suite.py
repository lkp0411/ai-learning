"""Day4 长上下文优化项复测：一键跑 5 组配置（+ 基线质量对照）。

每组：启动 llama-server（-c 16384 -np 4 --alias qwen2.5-3b-q4 + 额外参数）
    -> 等 /v1/models 200（记启动耗时）
    -> nvidia-smi 显存
    -> 跑 opt_retest.py（long/xlong × 并发 1/4）
    -> KV 量化组额外跑质量抽样（闭卷 quality_check 5 题 + RAG 长链路 5 题）
    -> 停服务。

输出：perf/opt_<配置>.json、perf/opt_suite_meta.json
"""
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent          # week_4_5_6
PERF = ROOT / "perf"
EXE = ROOT / "deploy" / "llama" / "llama-server.exe"
MODEL_FILE = ROOT / "models" / "gguf" / "qwen2.5-3b-instruct-q4_k_m.gguf"
ALIAS = "qwen2.5-3b-q4"
BASE_URL = "http://127.0.0.1:8080"
PY = sys.executable

CONFIGS = [
    {"name": "baseline", "extra": [], "retest": False, "quality": True},
    {"name": "flash", "extra": ["--flash-attn", "on"], "retest": True, "quality": False},
    {"name": "batch", "extra": ["-b", "512", "-ub", "512"], "retest": True, "quality": False},
    {"name": "ctx32k", "extra": ["-c", "32768"], "retest": True, "quality": False},
    {"name": "kv_q8_0", "extra": ["-ctk", "q8_0", "-ctv", "q8_0"], "retest": True, "quality": True},
    {"name": "kv_q4_0", "extra": ["-ctk", "q4_0", "-ctv", "q4_0"], "retest": True, "quality": True},
]


def vram_mib(retries=3):
    for i in range(retries):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True, timeout=10).strip().splitlines()[0]
            val = int(out)
            if val > 0:
                return val
        except Exception as e:
            print("nvidia-smi 读取失败:", e)
        time.sleep(2)
    return None


def kill_servers():
    subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3)


def port_free(port=8080):
    s = socket.socket()
    try:
        return s.connect_ex(("127.0.0.1", port)) != 0
    finally:
        s.close()


def wait_ready(timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = httpx.get(f"{BASE_URL}/v1/models", timeout=2)
            if r.status_code == 200:
                return time.time() - t0
        except Exception:
            pass
        time.sleep(0.5)
    return None


def start(cfg):
    args = [str(EXE), "-m", str(MODEL_FILE), "--host", "127.0.0.1", "--port", "8080",
            "-ngl", "99", "-c", "16384", "-np", "4", "--alias", ALIAS]  # 注意：extra 里若有 -c 会覆盖
    # extra 放在基础参数之后，同参数以最后一个为准（llama.cpp 行为）
    args += cfg["extra"]
    log = open(PERF / f"server_{cfg['name']}.log", "w", encoding="utf-8", errors="ignore")
    t0 = time.time()
    proc = subprocess.Popen(args, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
    ready = wait_ready()
    startup = (time.time() - t0) if ready is not None else None
    return proc, log, startup, ready


def stop(proc, log):
    try:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass
    try:
        proc.wait(timeout=10)
    except Exception:
        pass
    try:
        log.close()
    except Exception:
        pass
    time.sleep(2)


def main():
    if not port_free(8080):
        kill_servers()
    base_vram = vram_mib()
    print("桌面基线显存:", base_vram, "MiB")

    meta = {"base_vram_mib": base_vram, "configs": {}}
    for cfg in CONFIGS:
        name = cfg["name"]
        print(f"\n================ 配置 {name} extra={cfg['extra']} ================", flush=True)
        proc, log, startup, ready = start(cfg)
        if ready is None:
            print("服务启动失败，看日志:", PERF / f"server_{name}.log")
            stop(proc, log)
            meta["configs"][name] = {"extra": cfg["extra"], "error": "server not ready"}
            continue
        time.sleep(3)
        used = vram_mib()
        print(f"startup={startup:.2f}s  vram_used={used} MiB  (delta={None if used is None or base_vram is None else used-base_vram})", flush=True)

        rec = {
            "extra": cfg["extra"],
            "startup_s": round(startup, 2),
            "vram_used_mib": used,
            "vram_delta_mib": (used - base_vram) if (used and base_vram) else None,
        }

        try:
            if cfg["retest"]:
                env = dict(os.environ, PYTHONIOENCODING="utf-8")
                out = f"opt_{name}.json"
                r = subprocess.run([PY, str(PERF / "opt_retest.py"), "--label", name, "--out", out],
                                   cwd=str(PERF), env=env, capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", timeout=420)
                print(r.stdout[-1500:])
                if r.returncode != 0:
                    print("opt_retest stderr:", r.stderr[-800:])
                rec["opt_json"] = out
            if cfg["quality"]:
                env = dict(os.environ, PYTHONIOENCODING="utf-8")
                r = subprocess.run([PY, str(ROOT / "deploy" / "quality_check.py"),
                                    "--alias", ALIAS, "--n", "5"],
                                   cwd=str(ROOT), env=env, capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", timeout=180)
                print(r.stdout[-600:])
                if r.returncode == 0:
                    (PERF / f"quality_check_{name}.jsonl").write_text(
                        (ROOT / "quality_check_result.jsonl").read_text(encoding="utf-8"),
                        encoding="utf-8")
                    rec["quality_closed"] = f"quality_check_{name}.jsonl"
                env2 = dict(env, RAG_BACKEND="http", LLAMA_ALIAS=ALIAS)
                r = subprocess.run([PY, str(PERF / "kv_quality_rag.py"), "--out", f"kv_{name}_rag5.json"],
                                   cwd=str(PERF), env=env2, capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", timeout=300)
                print(r.stdout[-1200:])
                if r.returncode == 0:
                    rec["quality_rag"] = f"kv_{name}_rag5.json"
                else:
                    print("kv_quality_rag stderr:", r.stderr[-800:])
        finally:
            stop(proc, log)

        meta["configs"][name] = rec
        (PERF / "opt_suite_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print("已记录", name, flush=True)

    print("\n全部完成；meta 写入", PERF / "opt_suite_meta.json")


if __name__ == "__main__":
    main()
