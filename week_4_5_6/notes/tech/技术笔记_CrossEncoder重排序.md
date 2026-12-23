# 技术笔记：CrossEncoder 重排序（Rerank）

## 为什么需要 rerank

向量检索是单塔（bi-encoder）：查询和文档各自编码成向量，再算内积。查询和文档之间没有联合交互，遇到“多实体问句”“同主题干扰”就会排不准。重排序用交叉编码器（cross-encoder）把查询与文档拼接后送进模型打分，精度高得多。

## 两阶段检索架构

1. 粗排（召回）：双塔向量 + FAISS，从全库捞 top_k（如 10–50），宁滥勿缺。
2. 精排（重排）：CrossEncoder 对每个 (query, doc) 对打分，按分数重排取 final top_k。
3. 取舍：精确度提升，代价是延迟与算力；粗排候选越多越准越慢。

## 本项目的实现

- 模型：BAAI/bge-reranker-base，CrossEncoder("./models/bge-reranker-base")。
- retrieve.py：先 index.search(query_vec, fetch_k=10) 捞 10 条，再用 reranker.predict(pairs) 打分，sigmoid 归一化后降序取 top_k。
- 保留 vec_score（向量分）用于置信度判断；重排分数单独记录，避免拒答阈值失真。
- 实测：跨段多实体题（如“研发经费和失业率分别多少”）rerank 后 golden chunk 的排序显著上升；延迟约 +1.4 秒/题。

## 注意

- reranker 输出的是相关性分数而非概率，pytorch 输出经 sigmoid 才接近 0–1。
- 候选过少（如只捞 5 条）rerank 无从发挥，应多捞再精排。
- rerank 模型同样要本地缓存，注意与向量模型分开的目录。
