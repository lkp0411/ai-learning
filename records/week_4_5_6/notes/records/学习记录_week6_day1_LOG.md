# Week 6 · Day 1（2026-12-18）：llama.cpp 部署 + llama-server 验证

目标：把第 6 周的"部署 + 量化 + 吞吐"第一步走通——在原生 Windows 上装好 llama.cpp（CUDA 版）、下载 Qwen2.5-3B-Instruct GGUF（Q4_K_M）、启动 `llama-server` 并用 `/v1/chat/completions` 验证。

## 环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop，8151 MiB（8 GB） |
| 驱动 | 592.19（Windows） |
| llama.cpp | b13435（`version: 1.2.0-dev (build 13435, commit 0c93da0d7)`），Windows x64，CUDA 13.5 预编译版 |
| 模型 | Qwen2.5-3B-Instruct Q4_K_M（GGUF），2,104,932,768 B ≈ 2.0 GiB，sha256 `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d` |
| CUDA 运行库 | `cudart64_13.dll`（nvidia-cuda-runtime 13.5.76）；`cublas64_13.dll`、`cublasLt64_13.dll`、`nvblas64_13.dll`（nvidia-cublas 13.5.1.27）——来自 PyPI wheel |

## 0. 目录改名

- `python-demo/learning/week_4;5` → `python-demo/learning/week_4_5_6`（分号在 bash 里会被当语句分隔符，改名后命令行可以直接写路径）。
- `_add_docs.py`、`_extract_shiwuwu.py`、`_relabel.py`、`_split_shiwuwu.py` 里硬编码的旧路径已改成新路径；`answer.py`、`retrieve.py` 用的是 `..\week_3` 相对路径，不受影响。
- 旧空目录 `week_4;5` 被某个进程占着删不掉（里面文件已清空，只是目录句柄未释放），关掉相关进程后手动删即可。

## 1. 下载 llama.cpp（CUDA 13.5 版）

- 选 CUDA 13.5 版而不是 12.4 版：RTX 5060 是 Blackwell（sm_120），12.4 的预编译包不带 sm_120 kernel；驱动 592.19 支持 CUDA 13.x。
- 下载的两个 asset：`llama-b13435-bin-win-cuda-13.5-x64.zip`（230,106,910 B）和 `cudart-llama-bin-win-cuda-13.5-x64.zip`。
- 网络踩坑：
  1. GitHub 直连不稳定（连接重置）；`gh-proxy.com` 可用但只有约 0.04 MB/s，放弃。
  2. 改用 GitHub API 的 asset 端点（`https://api.github.com/repos/ggml-org/llama.cpp/releases/assets/<id>`，Accept: application/octet-stream）拿到 release-assets 签名地址，并行分片 + 断点续传，平均约 0.9–1.0 MB/s，230 MB 用了 268 s（脚本：`deploy/_dl/download_llama.py`）。
  3. cudart 的 asset 名是 `cudart-llama-bin-win-cuda-13.5-x64.zip`（**没有** b13435）。
  4. 并行分片每片都请求 api.github.com，触发了匿名限流（60 次/小时）→ cudart 的 zip 下不动。改为从 PyPI 取 CUDA 运行库 wheel：
     - `nvidia-cuda-runtime==13.5.76` → `cudart64_13.dll`
     - `nvidia-cublas==13.5.1.27` → `cublas64_13.dll`、`cublasLt64_13.dll`、`nvblas64_13.dll`
     - cublas wheel 391.9 MB，并行分片 8 线程平均 1.37 MB/s（脚本：`deploy/_dl/dl_cublas.py`）。
- 解压到 `deploy/llama/`（30 个 exe + 34 个 DLL，共 767 MB）。
- 验证 CUDA 后端：`deploy/llama/llama-cli.exe --list-devices`
  ```
  Available devices:
    CUDA0: NVIDIA GeForce RTX 5060 Laptop GPU (8150 MiB, 7043 MiB free)
  ```
  （没放 cudart/cublas DLL 时这里显示 `(none)`，只有 CPU 回退。）

## 2. 下载模型

- 魔搭：`Qwen/Qwen2.5-3B-Instruct-GGUF` → `qwen2.5-3b-instruct-q4_k_m.gguf`，实际大小 2,104,932,768 B（与仓库文件大小一致）。
- `modelscope` CLI 在沙箱里写 `~/.cache/modelscope/.lock` 被拒（`[WinError 5]`），改直链下载：
  `https://www.modelscope.cn/models/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/master/qwen2.5-3b-instruct-q4_k_m.gguf`
  用 requests 流式下载，891 s（约 2.4 MB/s）。
- 落盘：`models/gguf/qwen2.5-3b-instruct-q4_k_m.gguf`。

## 3. 启动 llama-server

在 `python-demo/learning/week_4_5_6/` 下：

```bash
deploy/llama/llama-server.exe -m models/gguf/qwen2.5-3b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 --port 8080 -ngl 99 -c 4096 --alias qwen2.5-3b
```

启动日志关键行：

```
load_model: loading model 'models/gguf/qwen2.5-3b-instruct-q4_k_m.gguf'
llama threadpool init, n_threads = 16
load_model: initializing, n_slots = 4, n_ctx_slot = 4096, kv_unified = 'true'
server_run_i: model loaded                    ← 约 2.45 s（从进程启动算）
server_on_li: listening on http://localhost:8080
```

加载完成后 `nvidia-smi`：**3723 MiB / 8151 MiB**（模型本体约 2.0 GiB，加上上下文/KV/运行时约 1.7 GiB）。

## 4. 验证 `/v1/chat/completions`

请求：`{"model":"qwen2.5-3b","messages":[{"role":"user","content":"用一句话解释什么是 RAG"}],"max_tokens":100,"temperature":0.1}`，连续 3 次（服务端日志给了每轮细分时间）：

| 轮次 | 客户端总耗时 | completion tokens | 端到端吞吐 | prompt eval | eval（生成） |
|---|---|---|---|---|---|
| 1 | 0.21 s | 24 | 115.4 tok/s | 47.38 ms / 35 tok（738.68 tok/s） | 194.76 ms / 23 tok（112.96 tok/s） |
| 2 | 0.24 s | 28 | 114.5 tok/s | 9.14 ms / 1 tok | 194.57 ms / 24 tok（118.21 tok/s） |
| 3 | 0.22 s | 24 | 108.8 tok/s | 8.21 ms / 1 tok | 232.07 ms / 28 tok（116.34 tok/s） |

- HTTP 200，usage：prompt 35 tokens，completion 23–28 tokens。
- 回答（第 1 轮）："RAG是一种问答系统，它通过将检索到的相关文档与问题结合，以生成更准确的答案。"
- 第 2、3 轮 prompt eval 只剩 1 个 token：这是 server 的 **prompt 前缀缓存**（日志 `selected slot by LCP similarity, f_sim_best = 1.000`），不是 bug；同一 prompt 再来一次只算新 token。
- 对比 week 3 实测的 3B fp16 transformers 生成速度 23.65 tok/s：Q4_K_M + llama.cpp 单请求约 **115 tok/s（约 4.9 倍）**。注意这里是单并发、max_tokens=100，并发表现留给 Day 2 的 `benchmark.py`。

## 5. 产物

```
week_4_5_6/
├── deploy/
│   ├── llama/                      # llama.cpp b13435 全部 exe/dll（含 CUDA 13.5 运行库）
│   ├── _dl/                        # 下载脚本（download_llama.py、dl_cublas.py）；大压缩包已清理
│   └── README.md                   # 启动/验证说明
├── models/gguf/qwen2.5-3b-instruct-q4_k_m.gguf   # 2.0 GiB
└── notes/records/学习记录_week6_day1_LOG.md  # 本文件
```

- 服务当前在后台运行：`http://127.0.0.1:8080`（job `bash-9479dc0aae0e44e5`）。
- `deploy/_dl` 下的大压缩包已删除（可用脚本按需重下）；`deploy/llama` 767 MB、`models/gguf` 2.0 GiB。

## 6. 坑 / 备忘

1. 沙箱里 `curl` 走 schannel 报 `SEC_E_NO_CREDENTIALS`，验证改用 Python requests（localhost HTTP 不受影响，但本次统一用 Python 测的）。
2. `week_4;5` 这种带分号的目录名，命令行里不加引号会被当成两条命令。
3. GitHub 匿名 API 限流 60 次/小时：并行分片下载时每一片都会打一次 api.github.com，容易秒满；要么先拿一次签名 URL 复用，要么走别的源（本次 cudart 改走 PyPI）。
4. `llama-server` 默认 `n_slots = 4`、`n_ctx_slot = 4096`，后面测并发要注意 `-c` 与 `--parallel`/`-np` 的关系（总上下文不是简单的 4×4096）。
5. Windows 控制台默认 GBK，中文输出会乱码；验证脚本加 `PYTHONIOENCODING=utf-8` 或 `-X utf8`。
6. 模型加载后显存 3.7 GB，距 8 GB 上限还有约 4.4 GB 余量——Day 4 测 Q8_0 / fp16 时可以直接用同一套流程对照。
