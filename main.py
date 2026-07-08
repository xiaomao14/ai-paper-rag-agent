from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from src.vector_store import VectorStoreManager
from src.rag_chain import create_chatbot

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
    vstore = VectorStoreManager(persist_dir="storage/chroma_db")
    retriever = vstore.get_retriever(k=5)
    chatbot = create_chatbot(retriever)
    print("[OK] RAG 系统初始化完成")


class Question(BaseModel):
    query: str


class Answer(BaseModel):
    answer: str
    sources: List[str]


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = os.path.join(os.path.dirname(__file__), "templates", "index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/health")
async def health():
    return {"status": "ok", "papers": 20}


@app.post("/ask")
async def ask_question(question: Question):
    global chatbot
    if not chatbot:
        raise HTTPException(status_code=503, detail="系统未初始化")
    
    try:
        result = chatbot.ask(question.query)
        return Answer(
            answer=result["answer"],
            sources=result["sources"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
