from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from pathlib import Path
import sys
import time

# 按脚本自身位置把项目根目录加入 sys.path，不依赖从哪个目录启动
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from answer import ask_rag  # 改写/检索/生成/校验都在 answer.ask_rag 里

app = FastAPI(title="RAG Assistant API")

# 改写数据结构，支持历史记录
class ChatRequest(BaseModel):
    question: str
    history: list | None = None # 形如 [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
    top_k: int = 5
    use_rerank: bool = False

class QueryResponse(BaseModel):
    answer: str
    verified: bool
    latency_ms: int
    citations: list
    rewritten_query: str | None = None # 返回改写后的问题，方便调试
    timing: dict | None = None # 各阶段耗时：rewrite / retrieve / generate / verify / total (ms)

@app.post("/query",response_model=QueryResponse)
#如果有人走到 /query 这个窗口，并且用 POST 的方式递进来一张纸条，你就执行下面这个函数来接待他
async def query_rag(req:ChatRequest):
    start = time.time()
    try:
        # 改写 + 检索 + 生成 + 校验，全部在 ask_rag 里
        # ask_rag 是同步阻塞的（检索/生成），放到线程池里跑，避免卡死整个事件循环
        ans, results, info = await run_in_threadpool(
            ask_rag,
            query=req.question,
            top_k=req.top_k,
            use_rerank=req.use_rerank,
            history=req.history or [],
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