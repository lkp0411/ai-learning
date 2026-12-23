# -*- coding: utf-8 -*-
import os, shutil

base = r"C:\Users\27200\Documents\deepseek-harness\default-workspace\python-demo\learning\week_4_5_6"
docs = os.path.join(base, "docs")
os.makedirs(docs, exist_ok=True)

files = {}

files["论文_RAG_检索增强生成.md"] = """# 论文笔记：Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks（RAG，Lewis et al., 2020）

## 摘要

大语言模型把参数化知识存储在权重里，但无法轻易更新，也容易在知识密集型任务上“一本正经地胡说”。本文提出 RAG：把预训练的参数化生成模型与一个非参数化的稠密向量检索器结合，先从维基百科语料中检索相关文档，再以检索结果作为条件生成答案。在开放域问答、生成式问答、事实核查等任务上，RAG 取得了当时的最优效果，并证明生成内容可以更具体、更多样、更符合事实。

## 方法

RAG 有两个组件：检索器（DPR 双塔编码器，用 FAISS 建索引做最大内积搜索）和生成器（BART 序列到序列模型）。论文比较了两种生成方式：RAG-Sequence 对每个问题用同一组检索文档生成整段答案；RAG-Token 对每个生成的 token 可以重新选择文档权重。训练时检索器与生成器联合微调，检索的文档被视为隐变量。

## 关键结论

1. 参数化知识与非参数化知识互补：检索让模型能用最新、可溯源的外部知识。
2. 生成质量与事实性同时提升，答案更具信息量。
3. 检索器在联合训练中会学到“对生成有用”的文档相关性。
4. 局限：检索结果错了，生成也会错；检索文档质量决定上限。

## 对本项目的启示

我们的本地 RAG 系统（Qwen2.5-1.5B 生成器 + bge-small-zh 检索器 + FAISS 索引）就是 RAG 论文的工程化复现。论文强调“检索是上限”，这也是我们做 rerank 与检索评测的原因：先保证文档召回，再谈生成。
"""

files["论文_DPR_稠密段落检索.md"] = """# 论文笔记：Dense Passage Retrieval for Open-Domain Question Answering（DPR，Karpukhin et al., 2020）

## 摘要

开放域问答传统上用 BM25 做稀疏检索，词面匹配无法识别同义改写。论文提出 DPR：用两个 BERT 双塔分别编码问题和段落，把两者映射到同一低维向量空间，再用内积（最大内积搜索）找最相关段落。DPR 在多个问答数据集上显著超过 BM25，是第一个在开放域问答上全面胜过稀疏检索的稠密方法。

## 方法

1. 双塔结构：问题编码器与段落编码器共享一个 BERT，输出向量做 L2 归一化。
2. 训练目标：正例是包含答案的段落，负例从 BM25 与同一批次的“in-batch”段落中选。
3. 索引：用 FAISS 存储段落向量，查询时找 top-k 相似段落。
4. 推理：检索结果交给阅读器抽取答案。

## 关键结论

- 稠密检索能处理同义、改写、跨词表达。
- 负例质量决定效果：in-batch 负例 + BM25 难负例组合最好。
- 双塔检索快、可扩展到百万级文档，但精度不如后续的交叉编码器精排。

## 对本项目的启示

我们的向量检索用的是单塔嵌入模型（bge-small-zh）加 FAISS FlatIP，思路与 DPR 相同：先归一化，再用内积衡量相似度。双塔只编码一次文档，适合建库；但查询与段落没有联合交互，精度有限，所以需要 rerank 补救。
"""

files["论文_BGE_C-Pack.md"] = """# 论文笔记：C-Pack: Packed Resources For General Chinese Embeddings（BGE，Xiao et al., 2023）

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
"""

files["论文_ColBERT_晚期交互.md"] = """# 论文笔记：ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT（Khattab & Zaharia, 2020）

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
"""

files["论文_RAGAS_评测.md"] = """# 论文笔记：RAGAS: Automated Evaluation of Retrieval Augmented Generation（Es et al., 2023）

## 摘要

RAG 系统的效果同时取决于检索质量与生成质量，但人工评估成本高。论文提出 RAGAS，一套基于大模型（LLM）的无参考自动评测框架，用少量指标评估 RAG 流水线，无需人工标注的参考答案。它把评测拆成检索侧与生成侧，支持对单个样本打分并聚合为系统分。

## 核心指标

1. Faithfulness（忠实性）：answer 中的每个事实是否都能在 retrieved contexts 中找到依据。
2. Answer Relevance（答案相关性）：答案是否切题，是否回应了问题。
3. Context Relevance / Precision：检索到的上下文有多少是真正相关的。
4. Context Recall：标准答案的事实是否被检索上下文覆盖（需要参考答案）。

## 方法

- 用 LLM 把答案拆成陈述句，逐条判断“能否由上下文推出”。
- 用 LLM 反向生成问题，与原问题比较语义相似度，衡量答案相关性。
- 检索侧判断上下文句子是否与问题相关、是否覆盖参考答案。

## 关键结论

- RAG 评测要区分“检索没找到”和“找到但模型答错/幻觉”。
- 无参考评测依赖 judge 模型，judge 本身会有偏差。
- 端到端 RAG 评测应同时看检索指标与生成指标。

## 对本项目的启示

我们没有采用 LLM judge，而是用了更朴素但可复现的规则：gold_chunk_ids 算 Recall@k、关键词/数值规则做忠实性验证、规则判定拒答与引用。RAGAS 提醒我们：只看“模型说得像不像”不够，必须把检索命中与生成忠实分开统计。
"""

files["技术笔记_RAG文本切分策略.md"] = """# 技术笔记：RAG 文本切分（Chunking）策略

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
"""

files["技术笔记_FAISS向量检索.md"] = """# 技术笔记：FAISS 索引与向量检索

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
"""

files["技术笔记_CrossEncoder重排序.md"] = """# 技术笔记：CrossEncoder 重排序（Rerank）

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
"""

files["技术笔记_RAG评测指标.md"] = """# 技术笔记：RAG 系统评测指标与常见坑

## 检索侧指标

1. Recall@k：正确 gold chunk 是否出现在检索结果前 k 条。多段 gold（multi 题）看是否全部/至少命中。
2. MRR / Rank：正确块排第几；适合衡量 rerank 效果。
3. 跨段题（multi）Recall@1 往往为 0：一个 query 向量只能靠近一个主题，需要 rerank 或查询改写。

## 生成侧指标

1. 拒答率：知识库里没有答案时模型是否说“根据现有资料，无法确定”。
2. 引用率：答案是否带 [n] 编号，且编号落在实际检索到的资料范围内。
3. 可验证率（Verified Rate）：输出结构校验通过且引用非空的比例。
4. 忠实性 / 幻觉：答案中的数字、实体能否在检索文本中找到；规则化校验用关键词/数字匹配。

## 常见坑

- gold_chunk_ids 在重建索引后必须重标，否则 Recall 是假的。
- 关键词规则会误判：答案里出现“不能”但意思不是拒答；数字带千分位、中文数字要归一化。
- 引用编号 [n] 是资料序号而非 chunk_id，校验时只能检查范围，不能检查正确性。
- judge 模型自身有偏差，规则评测可复现但覆盖面窄，两者要结合。

## 本项目演进

Day5 基线：Recall@1 45%、拒答 1/10、引用率 0%。Day6 优化后：拒答 10/10、引用 2–3 成、可验证率 15%。Day7 换 3B 模型后可验证率 95%。扩容到 300+ chunk 后要做 gold 重标再对比，验证退化点。
"""

for name, content in files.items():
    with open(os.path.join(docs, name), "w", encoding="utf-8") as f:
        f.write(content)

# copy learning records
srcs = [
    (r"..\week_2\week2-review.md", "学习记录_week2_review.md"),
    (r"..\week_3\week3-review.md", "学习记录_week3_review.md"),
    (r"..\week_3\LOG.md", "学习记录_week3_LOG.md"),
    (r"eval_report.md", "学习记录_eval_report.md"),
]
for src, dst in srcs:
    sp = os.path.join(base, src)
    if os.path.exists(sp):
        shutil.copyfile(sp, os.path.join(docs, dst))
        print("copied", dst)
    else:
        print("MISSING", sp)

# remove the old excerpt to avoid duplicate content (full text is split into 18 files)
old = os.path.join(docs, "十五五规划纲要节选.md")
if os.path.exists(old):
    os.remove(old)
    print("removed excerpt")

print("docs now:", len([f for f in os.listdir(docs) if f.endswith(('.md', '.txt'))]))
