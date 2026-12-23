# 论文笔记：ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT（Khattab & Zaharia, 2020）

## 摘要

基于 BERT 的 reranker 效果好但需要把“查询-文档”拼起来逐对计算，延迟高、难以扩展到大规模语料。论文提出 ColBERT：查询和文档分别用 BERT 编码成 token 级向量，再用“晚期交互”（MaxSim）计算相似度。这样文档可以离线预计算，在线只算查询编码与轻量交互，在效果接近 BERT reranker 的同时把延迟降低一到两个数量级。

## 方法

1. 文档/查询编码器：共享 BERT，对每个 token 输出上下文向量。
2. 晚期交互：对查询中每个 token，取它在文档所有 token 向量的最大相似度，再求和。
3. 索引：用倒排结构或近似算法对文档 token 向量做检索。
4. 重排：对候选文档计算 MaxSim 分数排序。

## 关键结论

- 交叉编码器精度高但慢；双塔快但精度低；晚期交互是折中。
- token 级交互能捕捉细粒度匹配，比单向量点积更能区分语义。
- 预计算文档表示是能落地的关键。

## 对本项目的启示

我们选择的是更简单的两阶段方案：双塔向量粗排（bge-small + FAISS） + CrossEncoder 精排（bge-reranker-base）。ColBERT 的思想说明了“粗排便宜、精排贵”的分工，也是我们评测里 Recall@k 与重排后 Top-k 变化的依据。
