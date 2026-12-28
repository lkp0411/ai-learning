import json
import os
import time          # 🔴 新增
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _first_existing(*paths):
    """按顺序返回第一个存在的目录，供“仓库默认路径 / 本地旧路径”兜底。"""
    for p in paths:
        if p and os.path.isdir(p):
            return p
    return paths[-1]


# 加载向量模型（可用环境变量 BGE_MODEL 覆盖）
BGE_PATH = _first_existing(
    os.environ.get("BGE_MODEL"),
    os.path.join(BASE_DIR, "models", "bge-small-zh-v1.5"),
    os.path.join(BASE_DIR, "..", "week_3", "models", "bge-small-zh-v1.5"),
)
model = SentenceTransformer(BGE_PATH)

RERANKER_PATH = _first_existing(
    os.environ.get("RERANKER_MODEL"),
    os.path.join(BASE_DIR, "models", "bge-reranker-base"),
)
_reranker = None


def get_reranker():
    """懒加载重排模型，不用 rerank 时不占内存。"""
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANKER_PATH, max_length=512)
    return _reranker


def load_index(index_dir=None):
    index_dir = index_dir or os.path.join(BASE_DIR, "index")
    index = faiss.read_index(f"{index_dir}/faiss.index")
    metadata = []
    with open(f"{index_dir}/metadata.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            metadata.append(json.loads(line))
    return index, metadata


_INDEX_CACHE = {}


def _get_index(index_dir):
    """索引只加载一次（按目录缓存），避免每次检索重读 FAISS 与 metadata。"""
    key = index_dir or os.path.join(BASE_DIR, "index")
    if key not in _INDEX_CACHE:
        _INDEX_CACHE[key] = load_index(key)
    return _INDEX_CACHE[key]


def retrieve(query, top_k=2, index_dir=None, use_rerank=False, fetch_k=10, return_timing=False):
    """检索。

    use_rerank=False：纯向量检索，返回 top_k。
    use_rerank=True ：向量粗排捞 fetch_k 个，再用 bge-reranker 精排，返回 top_k。

    return_timing=False：返回 results（list），与原来一致，向后兼容。
    return_timing=True ：返回 (results, timing)，timing 含 encode_ms / faiss_ms / rerank_ms / total_ms。
    """
    timing = {}
    t0 = time.perf_counter()

    index, metadata = _get_index(index_dir)

    # 🔥 BGE 模型对 query 必须加这句指令
    instruction = "为这个句子生成表示以用于检索相关文章："
    query_text = instruction + query

    # ① 问题编码
    query_vec = model.encode([query_text], convert_to_numpy=True)
    faiss.normalize_L2(query_vec)
    t1 = time.perf_counter()
    timing["encode_ms"] = (t1 - t0) * 1000

    # ② FAISS 向量搜索
    k = max(top_k, fetch_k) if use_rerank else top_k
    distances, indices = index.search(query_vec, k)
    t2 = time.perf_counter()
    timing["faiss_ms"] = (t2 - t1) * 1000

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx == -1:
            continue
        results.append({
            "score": float(dist),
            "vec_score": float(dist),
            "source": metadata[idx]["source"],
            "chunk_id": metadata[idx]["chunk_id"],
            "text": metadata[idx]["text"],
        })

    # ③ rerank（可选）
    if use_rerank and results:
        reranker = get_reranker()
        pairs = [[query, r["text"]] for r in results]
        logits = reranker.predict(pairs)
        probs = 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=float)))
        order = np.argsort(probs)[::-1]
        results = [{**results[i], "score": float(probs[i])} for i in order]
        t3 = time.perf_counter()
        timing["rerank_ms"] = (t3 - t2) * 1000
    else:
        timing["rerank_ms"] = 0.0

    timing["total_ms"] = (time.perf_counter() - t0) * 1000

    final = results[:top_k]
    if return_timing:
        return final, timing
    return final


if __name__ == "__main__":
    query = "专家系统为什么会崩溃？"
    for mode in (False, True):
        print(f"\n===== use_rerank={mode} =====")
        for i, res in enumerate(retrieve(query, top_k=3, use_rerank=mode)):
            print(f"--- {i+1} | score={res['score']:.4f} | vec={res['vec_score']:.4f} | {res['source']} | chunk {res['chunk_id']} ---")
            print(res["text"][:80].replace("\n", " "))

    # 单独打印 timing
    print("\n===== timing =====")
    _, t = retrieve(query, top_k=3, use_rerank=True, return_timing=True)
    print(t)