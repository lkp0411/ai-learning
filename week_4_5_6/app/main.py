from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import time

# 导入你的核心 ask_rag
import sys
# 把上一级的目录加到 Python 的搜索路径里，这样下面才能 import answer.py
sys.path.append("..")
from answer import ask_rag
from rewrite import rewrite_query

app = FastAPI(title="RAG Assistant API")

# 改写数据结构，支持历史记录
class ChatRequest(BaseModel):
    question: str
    history: list = [] # 形如 [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
    top_k: int = 5
    use_rerank: bool = False

class QueryResponse(BaseModel):
    answer: str
    verified: bool
    latency_ms: int
    citations: list
    rewritten_query: str = None # 返回改写后的问题，方便调试
    timing: dict = None # 各阶段耗时：rewrite / retrieve / generate / verify / total (ms)

@app.post("/query",response_model=QueryResponse)
#如果有人走到 /query 这个窗口，并且用 POST 的方式递进来一张纸条，你就执行下面这个函数来接待他
async def query_rag(req:ChatRequest):
    start = time.time()
    try:
        # 改写 + 检索 + 生成 + 校验，全部在 ask_rag 里
        ans, results, info = ask_rag(
            query=req.question,
            top_k=req.top_k,
            use_rerank=req.use_rerank,
            history=req.history,
        )

        citations = [
            {"chunk_id": r["chunk_id"], "source": r["source"]}
            for r in results
        ]

        latency = int((time.time() - start) * 1000)

        return QueryResponse(
            answer=ans,
            verified=info.get("verified", False),
            latency_ms=latency,
            citations=citations,
            rewritten_query=info.get("rewritten_query", req.question),
            timing=info.get("timing"),
        )
    except Exception as e:
        # 如果厨房失火了（比如模型没显存了），不让顾客看到一堆红字乱码
        # 而是返回一个标准的 500 错误，并说明原因
        raise HTTPException(status_code=500,detail=str(e))


@app.get("/health")
def health_check():
    return{"status":"ok","model_loaded":True}