# 论文笔记：C-Pack: Packed Resources For General Chinese Embeddings（BGE，Xiao et al., 2023）

## 摘要

论文提出 C-Pack，一套面向中文通用文本嵌入的资源包，包含训练数据 C-MTEB、评测基准 C-MTEB 与模型系列 BGE（BAAI General Embedding）。BGE 在中文检索、语义相似度、文本分类、聚类、重排等任务上取得了当时中文 embedding 的领先水平，并发布了一系列不同规模的模型，其中 bge-small-zh 只有约 24M 参数、512 维，适合本地轻量部署。

## 方法

1. 训练数据：大规模弱监督文本对（标题-正文、问答对、翻译对等），经过去重和过滤。
2. 模型：以 RetroMAE 预训练的中文 BERT 为底座，用对比学习微调。
3. 检索训练：查询端加 instruction 前缀，使用难负例对增强区分度。
4. 评测：C-MTEB 覆盖 6 类任务、35 个数据集。

## 关键结论

- 中文嵌入模型需要针对中文语料专门训练，通用英文模型效果较差。
- 查询端加入检索 instruction 对短查询检索有提升。
- 模型规模与效果正相关：small / base / large 可按场景取舍。

## 对本项目的启示

我们使用 bge-small-zh-v1.5（512 维）建库，句子向量已做归一化，FAISS 用内积等价余弦。论文提醒：短查询检索建议加 instruction；且 bge-small 是轻量模型，语义区分度有限，需要 rerank 与评测兜底。
