"""RAG 问答链模块

功能:
1. 构建完整的 RAG 流水线: 检索 -> 提示词 -> LLM 生成
2. 强制 LLM 在回答中标注引用来源
3. 支持多轮对话(上下文感知)

RAG 流水线:
用户问题
    |
    v
[Retriever] 从向量库检索相关论文段落
    |
    v
[Context] 拼接检索到的段落
    |
    v
[Prompt Template] 构造提示词: "基于以下论文内容回答问题..."
    |
    v
[LLM] 智谱 GLM-4 生成答案
    |
    v
[Output] 答案 + 引用来源
"""

import os
from typing import List, Optional

from dotenv import load_dotenv
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document

load_dotenv()


# 强制引用来源的 Prompt 模板
QUESTION_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""你是一个AI论文问答助手。请基于以下论文内容回答用户的问题。

要求:
1. 只基于提供的论文内容回答,可以结合你的知识补充
2. 回答必须用中文
3. 在回答中标注引用来源,格式为 [论文标题]
4. 如果提供的论文内容不足以回答问题,请说明"没有找到相关信息"

---
论文内容:
{context}
---

用户问题: {question}

请回答:
""",
)


class RAGChatbot:
    """RAG 问答机器人"""

    def __init__(self, retriever, persist_dir: str = "storage/chroma_db"):
        """
        参数:
            retriever: LangChain Retriever 对象
            persist_dir: 向量库持久化目录(用于加载)
        """
        self.retriever = retriever
        self.chain = self._build_chain()

    def _build_chain(self):
        """构建 RAG Chain"""
        api_key = os.getenv("OPENAI_API_KEY", "")
        base_url = os.getenv("OPENAI_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")

        llm = ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model=os.getenv("CHAT_MODEL", "glm-4-flash"),
            temperature=0.3,  # 低温度 = 更稳定的回答
            streaming=False,
            timeout=120,  # 120s timeout
            max_retries=2,
        )

        chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=self.retriever,
            chain_type_kwargs={"prompt": QUESTION_PROMPT},
            return_source_documents=True,  # 返回源文档
        )

        return chain

    def ask(self, question: str) -> dict:
        """
        提问。

        参数:
            question: 用户问题

        返回:
            {"answer": str, "sources": List[Document]}
        """
        result = self.chain.invoke({"query": question})

        answer = result.get("result", "")
        answer = "".join(ch for ch in answer if ord(ch) < 65536)
        sources = result.get("source_documents", [])

        # 格式化引用来源
        source_refs = []
        for doc in sources:
            title = doc.metadata.get("paper_title", "Unknown")
            source_refs.append(f"  - [{title}]")

        return {
            "answer": answer,
            "sources": source_refs,
        }

    def ask_streaming(self, question: str, callback=None):
        """
        流式提问(适合 Web 界面实时显示)。

        参数:
            question: 用户问题
            callback: 回调函数, 每次收到 token 时调用 callback(token)
        """
        api_key = os.getenv("OPENAI_API_KEY", "")
        base_url = os.getenv("OPENAI_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")

        llm = ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model=os.getenv("CHAT_MODEL", "glm-4-flash"),
            temperature=0.3,
            streaming=False,
            timeout=120,  # 120s timeout
            max_retries=2,
        )

        chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=self.retriever,
            chain_type_kwargs={"prompt": QUESTION_PROMPT},
            return_source_documents=True,
        )

        full_answer = ""
        for chunk in chain.stream({"query": question}):
            text = chunk.get("result", "")
            full_answer += text
            if callback:
                callback(text)

        sources = chain.invoke({"query": question}).get("source_documents", [])
        source_refs = []
        for doc in sources:
            title = doc.metadata.get("paper_title", "Unknown")
            source_refs.append(f"  - [{title}]")

        return {
            "answer": full_answer,
            "sources": source_refs,
        }


def create_chatbot(retriever) -> RAGChatbot:
    """便捷函数: 创建 RAG 聊天机器人"""
    return RAGChatbot(retriever=retriever)
