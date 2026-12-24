# 面试问答（RAG 项目）

1. **vLLM / llama.cpp 为什么快？**
   vLLM 靠 PagedAttention（显存按页管理 KV cache，避免碎片/预分配浪费）+ continuous batching（请求级动态组批，不等整批结束）；llama.cpp 靠 GGUF 量化（Q4/Q8 降低权重带宽）+ 多 slot 并行 + prompt 前缀缓存，且纯 C++ 原生跑在消费级 Windows。

2. **量化掉了多少质量？**
   Q4_K_M vs Q8_0 闭卷 10 题各有约 3 处事实错误，方向不同、数量接近（都有“十五五→十四五”混淆）；必须接 RAG 后 30 题同口径再判。代价/speed：Q4 快约 1.4×、省 1.1GB 显存（4.3GB vs 5.4GB）。

3. **8GB 卡怎么部署？**
   显存账本：Q4_K_M 4.3GB、Q8_0 5.4GB、fp16(transformers) 5.8GB；7B fp16 理论 15.24GB 跑不动。选 Q4_K_M + `-np 4/8`，`-ngl 99` 全放 GPU；RAG 默认 `-c 16384 -np 4`（每槽 4096 容纳长 prompt）。

4. **TTFT 和吞吐怎么取舍？**
   TTFT P50 几十 ms 不是瓶颈（短 prompt 下 22–38ms）；并发 1→4 吞吐 108→254 tok/s；`-np 8` 时并发 8 可达 338 tok/s（+41%）、P95(8) 4.14→2.89s、TTFT P95 1701→163ms；但长 prompt 每槽只剩 512 不够，RAG 默认仍是 `-np 4 -c 16384`。RAG 真实场景看端到端：稳态 0.5–0.8s，generate 占 76%–81%。

5. **为什么没上 vLLM？**
   本机 Windows 原生 + 未装 WSL2 + 8GB 显存 + Blackwell(sm_120) 兼容生态不稳定；vLLM 仅支持 Linux 且需更长安装链路。若换 Linux + 更大显存，会优先评估 vLLM。
