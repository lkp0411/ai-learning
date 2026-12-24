# 技术笔记：RAG 文本切分（Chunking）策略

## 为什么切分重要

RAG 检索的最小单位是 chunk。chunk 太大，向量被稀释、噪声多；chunk 太小，语义不完整、命中难。切分决定了召回上限，是 RAG 的第一道工序。

## 三种常见模式

1. fixed 固定长度：按字符数切，size=200、overlap=50。简单但会把一句话切断，破坏语义。
2. paragraph 按段落：按空行切分，保留自然段，适合结构松散的文章。
3. heading 按标题：用正则按 Markdown 标题（#、##、###）切分，每个标题下的一节自成一块。块自带标题，语义最完整，最适合结构化文档。

## 实操经验

- 尽量在文档里保留 # / ## 标题层级，heading 切分才能生效。
- 块间可保留少量 overlap，但 heading 切分一般不需要。
- 每块 200–500 字是比较健康的区间，过长可再按段落二次切分。
- chunk_id 要全局唯一、跨文件连续编号，评测集才能稳定引用。
- 文件名与标题应能说明主题，方便排查检索失败是“切分问题”还是“语义问题”。

## 本项目实现

ingest.py 里对每个 .md/.txt 调用 chunk(text, mode="heading")，全局 chunk_id 用 len(all_chunks) 递增，并记录 source、chunk_in_file、text 到 metadata.jsonl。扩建知识库后文档数增加、chunk 顺序变化，旧的 gold_chunk_ids 会全部失效，必须重建评测集。
