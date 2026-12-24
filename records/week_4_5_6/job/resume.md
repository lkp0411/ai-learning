# 简历 bullet（RAG 项目）

- 构建本地 RAG 问答系统（BGE-small-zh + FAISS + Qwen2.5），380 chunk / 35 篇文档，支持 heading 切分、bge-reranker 精排、多轮 Query Rewrite（改写均值 188ms）与 FastAPI `/query` 服务化。
- 自建 30 题评测集（单段/跨段/无答案），定位指令位置是拒答失效主因：Prompt 后置 + 代码拦截使拒答率 10%→90%；3B 对照将可验证率 15%→95%，代价 30 题耗时 67s→103s；数字级 groundedness 校验抓出 700万/十七% 等幻觉。
- 基于 llama.cpp 部署 Qwen2.5-3B GGUF（Q4_K_M vs Q8_0：快 1.4×、省 1.1GB），参数扫描确定 `-c 4096 -np 8` 使并发 8 吞吐 239→338 tok/s（+41%）、P95(8) 4.14→2.89s、TTFT P95 1701→163ms；RAG 稳态端到端 0.5–0.8s（generate 占 76%–81%）。
