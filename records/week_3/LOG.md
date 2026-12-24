# Week 3 · Day 3（2026-12-02）：显存账本与量化

## 环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop，8151 MiB（8 GB） |
| 驱动 | 592.19（Windows） |
| torch | 2.11.0+cu128 |
| transformers | 5.24.1 |
| bitsandbytes | 0.50.2 |

测法：`bench.py`，同一 prompt，`max_new_tokens=100`，greedy（`do_sample=False`）。

> 显存一列取 `torch.cuda.max_memory_allocated()`（只算 torch 张量，不含 CUDA context，所以比 `nvidia-smi` 略低 0.5 GB 左右）。

## 一、算力账单（实测）

| 模型 | 精度 | 实测显存占用 | 生成速度 (tok/s) | 100 token 总耗时 | 结论 |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | fp16 | 2.88 GB | **26.17** | 3.82 s | 轻松，8 GB 只用掉 1/3 |
| Qwen2.5-3B | fp16 | 5.76 GB | **23.65** | 4.23 s | 能跑，只剩约 2 GB 余量 |
| Qwen2.5-7B | fp16 | 14.21 GB* | **0.77** | 30 token 用了 38.72 s | 物理显存放不下，溢出到内存，慢到不可用 |
| Qwen2.5-7B | 4-bit (nf4) | 5.31 GB | **19.28** | 5.19 s | 能跑，速度和 3B fp16 接近 |

\* 7B fp16 的 14.21 GB 是"逻辑分配量"：`nvidia-smi` 同时显示 7880 / 8151 MiB，剩下的约 6.5 GB 被驱动换到了共享系统内存，见第三节。

## 二、7B fp16 为什么 8 GB 跑不起来（理论账）

1. **权重**：Qwen2.5-7B 是 7.62 B 参数，fp16 每个参数 2 字节
   `7.62e9 × 2 B = 15.24 GB`（磁盘上 safetensors 实测 14.19 GiB = 15.24 GB，对得上）
2. **8 GB 卡实际可用约 7.7 GB**（8151 MiB 要扣掉显示/系统占用）
   → 光权重就比可用显存多 **约 7.5 GB**，是容量的 **2 倍**
3. **KV cache**（GQA，28 层、4 个 KV 头、head_dim 128）：
   每 token `2 × 28 × 4 × 128 × 2 B = 57,344 B ≈ 56 KiB`
   - 1K 上下文 ≈ 56 MiB
   - 32K 上下文 ≈ 1.75 GiB
4. **其他**：激活值、CUDA context、cuBLAS workspace 等还要 0.5–1 GB

**结论：fp16 7B 的最低显存需求 ≈ 16–17 GB，8 GB 差一倍以上。** 这不是代码问题，是算术问题。

## 三、实测里最反直觉的一点：它没有 OOM

用 `device_map="auto"` 时，transformers/accelerate 会把放不下的层**自动 offload 到 CPU**，不会报错——这正是计划里写的"坑 2"。

强行 `device_map={"": 0}`（全部塞 GPU）时，Windows 的 NVIDIA 驱动（WDDM）默认开着 **System Memory Fallback**：显存满了不会 `CUDA out of memory`，而是把超出部分换到共享内存。

实测：

```
torch max_memory_allocated : 14.21 GiB
nvidia-smi                 : 7880 MiB / 8151 MiB
生成 30 token              : 38.72 s  →  0.77 tok/s
```

相当于比 3B fp16（23.65 tok/s）**慢 30 倍**——每次前向都要从内存里搬权重，PCIe 成了瓶颈。

> 面试口径：8 GB 上 7B fp16 **不是"能不能加载"的问题，而是"能不能用"的问题**。Linux 没有这个 fallback，会直接 CUDA OOM；Windows 会"假成功"，然后速度掉到 1 tok/s 以下。

## 四、4-bit 为什么能救回来

- 权重从 2 B/参数压到约 0.5 B/参数：`15.24 GB ÷ 4 ≈ 3.8 GB`
- 再加量化 scale/zero-point、反量化用的 fp16 激活：实测 **5.31 GB**
- `bnb_4bit_compute_dtype=torch.float16` 意味着**算的时候还是 fp16**，每层要做反量化，所以不是 4 倍加速——实测 19.28 tok/s，只比 3B fp16 慢 18%
- 代价是精度损失（nf4 + double quant 已尽量减小），以及 bitsandbytes 对 sm_120 的兼容性风险（本机 0.50.2 正常）

## 五、踩坑记录

1. **GBK 控制台 + emoji**：`print("📦 ...")` 在管道/非 UTF-8 终端下报 `UnicodeEncodeError: 'gbk' codec can't encode character '\U0001f4e6'`。解决：`PYTHONIOENCODING=utf-8`（或去掉 emoji）。
2. **`device_map="auto"` 不报错但会 offload**：看到显存没满、速度却只有 1 tok/s，先怀疑是不是有层跑在 CPU 上。
3. **`bench.py` 里的"首字延迟+总耗时"其实是 100 token 的端到端总耗时**，包含 prefill，不是真正的 TTFT。要测首 token 延迟得用 `TextIteratorStreamer` 从第一个 chunk 计时。
4. `torch_dtype` 在 transformers 5.x 已弃用，建议改 `dtype=`。

## 六、验收问答（面试口径，问题 + 答案）

**Q1：7B fp16 模型为什么在 8 GB 显卡上跑不起来？请算理论显存。**

A：权重就放不下。Qwen2.5-7B 有 7.62 B 参数，fp16 每参数 2 字节：

```
7.62e9 × 2 B = 15.24 GB
```

8 GB 卡实际可用约 7.7 GB，**光权重就是可用显存的 2 倍**，还差约 7.5 GB。再算上 KV cache（28 层、4 个 KV 头、head_dim 128 → 56 KiB/token，1K 上下文 56 MiB、32K 上下文 1.75 GiB）、激活值和 CUDA context（0.5–1 GB），最低要 **16–17 GB**。所以不是配置问题，是算术上就不可能。

补充：Windows 驱动有 System Memory Fallback，实际表现不是 OOM，而是把 6.5 GB 挪到内存，速度掉到 **0.77 tok/s**（Linux 上才会直接 CUDA OOM）。

---

**Q2：`bench.py` 输出的 tokens/s 准确吗？怎么算的？**

A：算的是 `output_len / total_time`，其中 `total_time` 前后各加了一次 `torch.cuda.synchronize()`，避免 GPU 异步执行导致计时偏小——这一点是准的。

但它测的是**端到端吞吐**（prefill + 100 次 decode），严格说不是纯 decode 速度，也不是首 token 延迟（TTFT）。100 token 时 prefill 只占零点几秒，误差可接受；如果要汇报 TTFT，需要用 `TextIteratorStreamer` 从第一个 chunk 开始计时，代码里目前没有。

---

**Q3（延伸）：既然 4-bit 把权重压到 1/4，为什么速度没有快 4 倍？**

A：4-bit 只压缩**存储**，计算时仍要反量化回 fp16（`bnb_4bit_compute_dtype=torch.float16`），每层都有反量化开销；而且 decode 阶段本来就是显存带宽瓶颈。所以 4-bit 的主要收益是**省显存**（15.24 GB → 约 3.8 GB），不是提速。实测 7B 4-bit 19.28 tok/s，只比 3B fp16 慢 18%。

---

**Q4（延伸）：KV cache 的显存怎么估算？**

A：

```
KV = 2(K和V) × 层数 × KV头数 × head_dim × 每元素字节数 × token 数
```

Qwen2.5-7B：`2 × 28 × 4 × 128 × 2 B = 56 KiB/token`。因为用了 GQA（只有 4 个 KV 头，而注意力头有 28 个），KV cache 比同等 MHA 模型小 7 倍。1K 上下文 56 MiB，32K 上下文 1.75 GiB——这就是长上下文吃显存的原因。

## 今日三行

- **写了什么**：`bench.py` 跑完 1.5B / 3B / 7B(4-bit) 三组，并单独做了 7B fp16 的溢出实验，产出这张算力账单。
- **卡在哪**：无（7B fp16 的"OOM"预期落空，实际是驱动 fallback 导致 0.77 tok/s，已记录原因）。
- **明天第一件事**：把 4-bit 的生成质量抽 5 条和 3B fp16 对比一下，确认量化没把回答质量压垮。
