# 简历 bullet（RAG 项目）

- 构建本地 RAG 问答系统（BGE-small-zh + FAISS + Qwen2.5-1.5B），支持 35 篇文档 / 380 chunk 知识库、heading 切分、bge-reranker 精排与多轮 Query Rewrite，FastAPI 封装 `/query` 接口，30 题平均约 2.2s/题。
- 自建 30 题评测集（单段/跨段/无答案），定位“指令位置”是拒答失效主因：Prompt 后置 + 代码拦截使拒答率 10%→90%；引入 reranker 使跨段首位命中 90%→100%、Recall@2 80%→90%，代价 30 题耗时 +60%。
- 设计 JSON 结构化输出 + 四步交叉校验 + 数字级 groundedness 校验，抓出「700万」「十七%」等数字幻觉；同口径对照 1.5B 与 3B，可验证率 15%→95%，30 题耗时 67s→103s，定位瓶颈在模型指令遵循而非检索流程。
