"""启动 Q8_0 llama-server 并测量「启动到可服务」耗时（供 Day 3 量化对比记录）。

用法：在 week_4_5_6 下执行 python deploy/start_q8_timed.py
输出：STARTUP_SEC <秒数>，然后持续等待服务进程（Ctrl+C 结束）。
"""
import os
import subprocess
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "deploy", "llama", "llama-server.exe")
ARGS = [
    EXE,
    "-m", "models/gguf/qwen2.5-3b-instruct-q8_0.gguf",
    "--host", "127.0.0.1", "--port", "8080",
    "-ngl", "99", "-c", "4096",
    "--alias", "qwen2.5-3b-q8", "-np", "4",
]

if __name__ == "__main__":
    log = open(os.path.join(ROOT, "deploy", "server_q8.log"), "w", encoding="utf-8")
    t0 = time.perf_counter()
    p = subprocess.Popen(ARGS, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    while True:
        try:
            urllib.request.urlopen("http://127.0.0.1:8080/v1/models", timeout=1).read()
            break
        except Exception:
            if p.poll() is not None:
                break
            time.sleep(0.05)
    print("STARTUP_SEC", round(time.perf_counter() - t0, 2), flush=True)
    p.wait()
