# deploy — llama.cpp 本地推理服务（Week 6）

## 目录

| 路径 | 内容 |
|---|---|
| `llama/` | llama.cpp Windows x64 CUDA 13.5 预编译包（b13435 / 1.2.0-dev，commit 0c93da0d7），含 exe、DLL 和 CUDA 运行库 |
| `_dl/` | 下载脚本留档（大压缩包已删，需要可重下） |
| `../models/gguf/qwen2.5-3b-instruct-q4_k_m.gguf` | 模型（2.0 GiB，sha256 `626b4a66…15c62d`） |

> CUDA 运行库说明：官方 `llama-*.zip` 不含 CUDA runtime/cuBLAS。这里的 `cudart64_13.dll`（nvidia-cuda-runtime 13.5.76）和 `cublas64_13.dll` / `cublasLt64_13.dll` / `nvblas64_13.dll`（nvidia-cublas 13.5.1.27）是从 PyPI wheel 里提取后放进 `llama/` 的（GitHub API 限流导致官方 cudart 包没下成）。缺这些 DLL 时 `llama-cli --list-devices` 只显示 `(none)`。

## 启动

**给 RAG 用的命令**（长 prompt，`-c 16384 -np 4`，每槽 4096 token；alias 必须和 `answer.py` 的 `LLAMA_ALIAS` 一致）：

```bash
cd python-demo/learning/week_4_5_6
deploy/llama/llama-server.exe -m models/gguf/qwen2.5-3b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 --port 8080 -ngl 99 -c 16384 -np 4 --alias qwen2.5-3b-q4
```

**短 prompt 基准 / 评测命令**（`-c 4096 -np 8`，参数扫描中并发 8 最优；Day 7 的 `perf/baseline.json` 这一轮用的是 `-c 4096 -np 4`）：

```bash
deploy/llama/llama-server.exe -m models/gguf/qwen2.5-3b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 --port 8080 -ngl 99 -c 4096 -np 8 --alias qwen2.5-3b-q4
```

**基准测试脚本（`scan_params.py` / `benchmark.py`）用短 prompt，不需要 16k**，它们自己会用 `-c 4096 -np 4/8/2` 启动 server。

- `-ngl 99`：所有层放 GPU
- `-c/--ctx-size`：**所有槽共享的总上下文**，每槽上下文 = `-c / -np`。例如 `-c 4096 -np 4` → 每槽 1024；`-c 16384 -np 4` → 每槽 4096
- `-np/--parallel`：并发槽位数（默认 4）；并发请求超过槽位数会排队
- `--alias`：客户端 `model` 字段要匹配的名字（`answer.py` 默认 `qwen2.5-3b-q4`）
- 启动约 2.5 s，Q4_K_M + 4096 时显存约 3.7 GB
- RAG 长 prompt 若用 `-c 4096 -np 4`，第 3 题（1033 token）就会 400 报错；`-c 8192` 也不够（#4 2107 token 超过 2048/槽），必须 `-c 16384 -np 4`

## 验证

```bash
python -X utf8 - <<'EOF'
import requests
r = requests.post('http://127.0.0.1:8080/v1/chat/completions', json={
    'model': 'qwen2.5-3b-q4',
    'messages': [{'role': 'user', 'content': '用一句话解释什么是 RAG'}],
    'max_tokens': 100, 'temperature': 0.1,
})
print(r.status_code, r.json()['choices'][0]['message']['content'])
EOF
```

- `curl` 在本机沙箱里走 schannel 会报 `SEC_E_NO_CREDENTIALS`，验证用 Python requests 即可。
- 如果换了别的 llama.cpp 版本：`llama-cli.exe --list-devices` 应显示 `CUDA0: NVIDIA GeForce RTX 5060 Laptop GPU`，否则检查 DLL 是否齐全。

详细过程与数据见 `../notes/records/学习记录_week6_day1_LOG.md` 与 `../bench_result.md`。

## 推荐启动配置（按场景，2026-12-29 复测后）

公共参数：`-m models/gguf/qwen2.5-3b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 8080 -ngl 99 --alias qwen2.5-3b-q4`。

| 场景 | 推荐参数 | 原因（实测） |
|---|---|---|
| 短 prompt 压测（问题十几 token，输出 ≤128） | `-c 4096 -np 8` | 参数扫描并发 8 吞吐 239→338 tok/s（+41%）、P95(8) 4.14→2.89s |
| RAG 长 prompt（检索 5 段资料，prompt 约 2100 token） | `-c 16384 -np 4` | 每槽 = 16384/4 = 4096；实测 RAG prompt 2107 token，`-c 4096/8192` 会 400。可另加 `--flash-attn`、`--cache-type-k q8_0 --cache-type-v q8_0`（画质/速度收益见 `perf/perf_report.md` §4），但别减少 `-c` |
| 混合负载（短/中/长/xlong 请求混跑） | `-c 16384 -np 4` | 100 请求并发 4/8 实测 failed=0；并发 4 吞吐 251 tok/s、TTFT P95 0.50s；并发 8 吞吐 275 tok/s、TTFT P95 1.76s（超 4 槽排队） |

> `-c` 是所有槽共享的总上下文，每槽 = `-c / -np`；RAG prompt 2107 token 要求每槽 ≥ 4096，所以 `-np 8` 配 `-c 4096` 时每槽只有 512，RAG 请求会直接 400。

**投机解码（可选，实测收益有限，不推荐）**：需额外 `-md models/gguf/qwen2.5-0.5b-instruct-q4_k_m.gguf -ngld 99` 启动；同日对照（同 16384/4）短 prompt 并发 1/4、long/xlong 并发 1 吞吐变化 -3%~+2%（噪声内），显存 +116 MiB（3895→4011 MiB）。详见 `perf/perf_report.md` §6。
