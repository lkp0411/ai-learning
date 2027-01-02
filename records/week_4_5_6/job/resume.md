# 简历 bullet（RAG 项目）

- 构建本地 RAG 问答系统（BGE-small-zh + FAISS + Qwen2.5），277 chunk / 22 篇文档，支持 heading 切分、bge-reranker 精排、多轮 Query Rewrite（改写均值 188ms）与 FastAPI `/query` 服务化。
- 自建 30 题评测集（单段/跨段/无答案），定位指令位置是拒答失效主因：Prompt 后置 + 代码拦截使拒答率 10%→90%；3B 对照将可验证率 15%→95%，代价 30 题耗时 67s→103s；数字级 groundedness 校验抓出 700万/十七% 等幻觉。
- 基于 llama.cpp 部署 Qwen2.5-3B GGUF（Q4_K_M vs Q8_0：快 1.4×、省 1.1GB），P95 分位数修复后实测并发 1/4/8 吞吐 98.9/173.7/189.6 tok/s（无缓存短 prompt），参数扫描确定 `-c 4096 -np 8` 使并发 8 吞吐 239→338 tok/s（+41%）、P95(8) 4.14→2.89s、TTFT P95 1701→163ms；RAG 长 prompt 需 `-c 16384 -np 4`（每槽 4096），TTFT 随 prompt 长度约 0.20ms/token；KV cache 公式实算每 token 36KB（fp16），4 槽 4096 = 576 MiB；RAG 端到端稳态 460ms（generate 80%、rerank 19%），FastAPI 异步修复后并发 4 wall 2.58→1.25s。

- 手写工具调用 Agent（不依赖 LangChain）：实现 ReAct 循环（LLM → tool_calls → role=tool 回填，max_steps=6、同参连续 3 次熔断、30s 超时、2k/24k 字符截断、空答案兜底）；定义 3 个工具（search_docs / read_doc / calculator，含路径校验与 AST 白名单）；自建 19 题 6 类评测集与 6 项自动评分，三组对照 Agent 13/19 (68.4%) vs 裸模型 10/19 (52.6%) vs 单轮 RAG 13/19；Prompt 优化后 18 题 8/18→13/18，并定位失败为检索召回（t07）、工具组合选择（t10–t12）与多轮指代未改写（t19）。
