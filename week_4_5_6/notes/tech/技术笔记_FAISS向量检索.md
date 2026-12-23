# 技术笔记：FAISS 索引与向量检索

## FAISS 是什么

FAISS 是 Meta 开源的向量相似度检索库，支持十亿级向量的近邻搜索。核心抽象是 Index：add 添加向量、search 返回距离与下标、write_index/read_index 持久化。

## 常用索引

1. IndexFlatIP / IndexFlatL2：暴力穷举，精确但慢，只适合几万到几十万向量。
2. IndexIVFFlat：倒排聚类，先找最近的 nprobe 个簇再穷举，速度与召回需权衡。
3. IndexHNSWFlat：图索引，查询快、内存占用较高，适合在线服务。
4. 内积 vs L2：把向量做 L2 归一化后，内积等于余弦相似度，这是 RAG 常用做法。

## 关键操作

- 归一化：faiss.normalize_L2(embeddings)，索引类型用 IndexFlatIP。
- 检索：distances, indices = index.search(query_vec, top_k)，返回形状是 [nq, k]。
- 先粗排多捞（如 10–50 条），再用 rerank 精排，是常见的两阶段架构。
- 持久化：faiss.index + metadata.jsonl 必须成对保存，否则下标与内容对不上。

## 常见坑

- 没归一化就用内积，结果不是余弦相似度。
- 重建索引后旧 metadata 与新 index 不匹配，查询结果错位。
- 只备份 faiss.index 没备份 metadata.jsonl，或反之。
- 增加文档数后，chunk_id 必须重编，评测集 gold 必须同步更新。

## 本项目数据

33 chunk 时 faiss.index 约 66 KB（512 维 float32）；向量维度 512，IndexFlatIP 暴力检索 300+ chunk 仍可毫秒级完成。
