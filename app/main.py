# uv run super-rag
# uv run rag-eval


from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.agent.chat_agent import ChatAgent
from app.config import settings
from app.eval.runner import RAGEvalRunner
from app.rag.rag_service import RAGService

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

rag_service = RAGService()
chat_agent = ChatAgent(rag_service)


@asynccontextmanager
async def lifespan(app: FastAPI):
    results = rag_service.index_all()
    indexed = [r for r in results if r.get("chunks", 0) > 0]
    print(f"[三支一扶 RAG] 已索引 {len(indexed)} 个考题集合")
    yield


app = FastAPI(
    title="江苏三支一扶考题 Agent",
    description="历年真题与答案检索问答",
    lifespan=lifespan,
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    collection_id: str = Field(..., description="考题集合文件夹名称，如 2024")
    message: str = Field(..., min_length=1)
    history: list[ChatMessage] = Field(default_factory=list)


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    mode: str
    collection_id: str
    search_query: str = ""
    query_rewritten: bool = False


@app.get("/")
async def index_page():
    html = STATIC_DIR / "index.html"
    if not html.is_file():
        raise HTTPException(404, "前端页面未找到")
    return FileResponse(html)


@app.get("/api/collections")
async def list_collections():
    return {"collections": rag_service.list_collections()}


@app.post("/api/collections/{collection_id}/index")
async def index_collection(collection_id: str):
    return rag_service.index_collection(collection_id)


@app.post("/api/index-all")
async def index_all():
    return {"results": rag_service.index_all()}


class EvalRunRequest(BaseModel):
    reindex: bool = False
    k_values: list[int] | None = Field(default=None, description="默认 1,3,5")


@app.post("/api/eval/run")
async def run_rag_eval(req: EvalRunRequest = EvalRunRequest()):
    """运行 RAG 检索评测，日志与 JSON 报告写入 logs/rag_eval/。"""
    k_values = req.k_values
    if k_values is None:
        k_values = [int(x) for x in settings.eval_k_values.split(",") if x.strip()]
    runner = RAGEvalRunner(rag_service, k_values=k_values)
    summary, log_file, json_file = runner.run(reindex=req.reindex)
    return {
        "summary": summary.model_dump(),
        "log_file": str(log_file),
        "json_file": str(json_file),
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    collections = {c["id"] for c in rag_service.list_collections()}
    if req.collection_id not in collections:
        raise HTTPException(
            404,
            f"考题集合「{req.collection_id}」不存在，请在 data/exams/ 下创建对应文件夹",
        )

    history = [m.model_dump() for m in req.history]
    result = chat_agent.answer(req.collection_id, req.message, history)
    return ChatResponse(
        answer=result["answer"],
        sources=result["sources"],
        mode=result["mode"],
        collection_id=req.collection_id,
        search_query=result.get("search_query", req.message),
        query_rewritten=result.get("query_rewritten", False),
    )


def run():
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )


if __name__ == "__main__":
    run()
