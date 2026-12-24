# 论文笔记：RAGAS: Automated Evaluation of Retrieval Augmented Generation（Es et al., 2023）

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
