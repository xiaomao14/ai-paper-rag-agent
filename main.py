from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from src.vector_store import VectorStoreManager
from src.rag_chain import create_chatbot, ENABLE_RERANK, ENABLE_VALIDATOR

app = FastAPI(title="AI 论文问答助手", version="1.0")

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局 chatbot 实例
chatbot = None
vstore = None


@app.on_event("startup")
async def startup():
    global chatbot, vstore
    print("[INFO] 初始化 RAG 系统...")
    print(f"[CONFIG] ENABLE_RERANK = {ENABLE_RERANK}")
    print(f"[CONFIG] ENABLE_CITATION_VALIDATOR = {ENABLE_VALIDATOR}")
    
    vstore = VectorStoreManager(persist_dir="storage/chroma_db")
    
    # Rerank 模式下检索 top_k=10,否则 top_k=5
    retriever_k = 10 if ENABLE_RERANK else 5
    retriever = vstore.get_retriever(k=retriever_k)
    
    chatbot = create_chatbot(retriever)
    print("[OK] RAG 系统初始化完成")


class Question(BaseModel):
    query: str


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = os.path.join(os.path.dirname(__file__), "templates", "index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "papers": 20,
        "rerank_enabled": ENABLE_RERANK,
        "validator_enabled": ENABLE_VALIDATOR,
    }


@app.post("/ask")
async def ask_question(question: Question):
    global chatbot
    if not chatbot:
        raise HTTPException(status_code=503, detail="系统未初始化")

    try:
        result = chatbot.ask(question.query)
        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "original_query": result["original_query"],
            "rewritten_query": result["rewritten_query"],
            "rerank_info": result.get("rerank_info", {}),
            "validator_info": result.get("validator_info", {}),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)