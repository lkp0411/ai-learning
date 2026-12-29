# 面试问答（RAG 项目）

1. **vLLM / llama.cpp 为什么快？**
   vLLM 靠 PagedAttention（显存按页管理 KV cache，避免碎片/预分配浪费）+ continuous batching（请求级动态组批，不等整批结束）；llama.cpp 靠 GGUF 量化（Q4/Q8 降低权重带宽）+ 多 slot 并行 + prompt 前缀缓存，且纯 C++ 原生跑在消费级 Windows。

2. **量化掉了多少质量？**
   Q4_K_M vs Q8_0 闭卷 10 题各有约 3 处事实错误，方向不同、数量接近（都有“十五五→十四五”混淆）；接 RAG 后 30 题同口径：拒答率 10/10 vs 10/10（靠工程约束）、可验证率 80% vs 90%、数字幻觉 3 vs 1，方向上 Q8 略好但样本小（n=20 可答）不作强结论。Q4 快约 1.4×、省 1.1GB 显存（4.3GB vs 5.4GB）。

3. **8GB 卡怎么部署？**
   显存账本：Q4_K_M 4.3GB、Q8_0 5.4GB、fp16(transformers) 5.8GB；7B fp16 理论 15.24GB 跑不动。选 Q4_K_M + `-np 4/8`，`-ngl 99` 全放 GPU；RAG 默认 `-c 16384 -np 4`（每槽 4096 容纳长 prompt）。

4. **TTFT 和吞吐怎么取舍？**
   TTFT P50 短 prompt 下 29→112ms（并发 1→8）不是瓶颈，但并发 8 的 TTFT P95 升到 1.54s（4 个 slot 排队）；无缓存短 prompt 并发 1/2/4/8 吞吐 98.9/148.7/173.7/189.6 tok/s，并发 4 后基本饱和。`-np 8` 的短 prompt 扫描（另一组、`-c 4096`）把并发 8 吞吐从 239 提到 338 tok/s（+41%）、P95(8) 4.14→2.89s、TTFT P95 1701→163ms，但长 prompt 每槽只剩 512 不够，RAG 默认仍是 `-np 4 -c 16384`。RAG 真实场景看端到端：profile 稳态 460ms（generate 80%），e2e_latency 另一轮 677ms。

5. **为什么没上 vLLM？**
   本机 Windows 原生 + 未装 WSL2 + 8GB 显存 + Blackwell(sm_120) 兼容生态不稳定；vLLM 仅支持 Linux 且需更长安装链路。若换 Linux + 更大显存，会优先评估 vLLM。

6. **RAG 端到端瓶颈在哪？**
   profile_rag（10 题）稳态 460ms：generate 366ms（80%）、rerank 88ms（19%）、encode 5.4ms、faiss 0.07ms、verify 可忽略。优化顺序：控制 max_tokens、精简 prompt/资料条数、rerank 可选化（88ms 换首位命中 90%→100%，性价比高可保留）；FastAPI `async def` 里同步调 `ask_rag` 会阻塞事件循环，`run_in_threadpool` 修复后并发 4 的 wall 2.58→1.25s（p50 1.03→0.40s）、并发 8 2.57→1.14s。`e2e_latency.json`（另一轮）total mean 677ms，generate 占 83%，结论一致。
