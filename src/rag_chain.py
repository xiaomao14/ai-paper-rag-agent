"""RAG 问答链模块

功能:
1. 构建完整的 RAG 流水线: 
   Query Rewrite -> 向量检索(top_k=10) -> Rerank(top_k=3) -> LLM 生成 -> Citation Validator
2. 强制 LLM 在回答中标注引用来源
3. 支持多轮对话(上下文感知)
4. 可配置启用/禁用 Rerank 和 Citation Validator

RAG 流水线:
用户问题
    ↓
[Query Rewrite] 使用 LLM 优化检索 query
    ↓
[Retriever] 从向量库检索 top_k=10 相关段落
    ↓
[Reranker] 重新打分排序,精选 top_k=3
    ↓
[Context] 拼接精选后的段落
    ↓
[Prompt Template] 构造提示词
    ↓
[LLM] 智谱 GLM-4 生成答案
    ↓
[Citation Validator] 验证答案忠实度
    ↓
[Output] 答案 + 引用来源 + 验证信息
"""

import os
import json
from typing import List, Optional, Tuple

from dotenv import load_dotenv
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document

load_dotenv()

# 功能开关配置
ENABLE_RERANK = os.getenv("ENABLE_RERANK", "True").lower() in ("true", "1", "yes")
ENABLE_VALIDATOR = os.getenv("ENABLE_CITATION_VALIDATOR", "True").lower() in ("true", "1", "yes")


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
        self.enable_rerank = ENABLE_RERANK
        self.enable_validator = ENABLE_VALIDATOR
        self.chain = self._build_chain()
        self.query_rewriter = self._build_query_rewriter()
        
        # 初始化 Reranker
        if self.enable_rerank:
            self.reranker = self._build_reranker()
            print("[OK] Rerank 已启用 (top_k=10 -> 精排 -> top_k=3)")
        else:
            self.reranker = None
            print("[INFO] Rerank 已禁用,使用原始向量检索")
        
        # 初始化 Citation Validator
        if self.enable_validator:
            self.validator = self._build_validator()
            print("[OK] Citation Validator 已启用")
        else:
            self.validator = None
            print("[INFO] Citation Validator 已禁用")

    def _build_query_rewriter(self):
        """构建 Query Rewrite 组件"""
        from src.query_rewriter import QueryRewriter
        return QueryRewriter()

    def _build_reranker(self):
        """构建 Reranker 组件"""
        from src.reranker import create_reranker
        return create_reranker(top_k=10, final_k=3)

    def _build_validator(self):
        """构建 Citation Validator 组件"""
        from src.citation_validator import create_citation_validator
        return create_citation_validator(max_retries=2)

    def _build_chain(self):
        """构建 RAG Chain"""
        api_key = os.getenv("OPENAI_API_KEY", "")
        base_url = os.getenv("OPENAI_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")

        llm = ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model=os.getenv("CHAT_MODEL", "glm-4-flash"),
            temperature=0.3,
            streaming=False,
            timeout=120,
            max_retries=2,
        )

        chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=self.retriever,
            chain_type_kwargs={"prompt": QUESTION_PROMPT},
            return_source_documents=True,
        )

        return chain

    def _retrieve_and_rerank(self, query: str):
        """
        检索并重排序
        
        参数:
            query: 查询语句
            
        返回:
            (最终文档列表, rerank_info)
        """
        # Step 1: 向量检索 top_k=10
        documents = self.retriever.get_relevant_documents(query)
        initial_count = len(documents)
        print(f"[RETRIEVE] 向量检索返回 {initial_count} 个候选")
        
        if not documents:
            return [], {"enabled": False, "error": "No documents retrieved"}
        
        # Step 2: Rerank (如果启用)
        if self.enable_rerank and self.reranker:
            rerank_result = self.reranker.rerank(query, documents)
            final_docs = rerank_result.reranked_docs
            rerank_info = {
                "enabled": True,
                "initial_count": initial_count,
                "final_count": len(final_docs),
                "scores": [(rank + 1, score) for rank, score in rerank_result.scores],
            }
            print(f"[RERANK] 精选完成,剩余 {len(final_docs)} 个文档")
        else:
            # 不使用 Rerank,直接使用向量检索结果的前3个
            final_docs = documents[:3]
            rerank_info = {
                "enabled": False,
                "initial_count": initial_count,
                "final_count": len(final_docs),
            }
            print(f"[NO_RERANK] 直接使用向量检索结果前 {len(final_docs)} 个")
        
        return final_docs, rerank_info

    def _generate_with_docs(self, query: str, documents: List[Document]) -> dict:
        """
        使用指定文档生成答案
        
        参数:
            query: 查询语句
            documents: 文档列表
            
        返回:
            {answer, source_documents}
        """
        api_key = os.getenv("OPENAI_API_KEY", "")
        base_url = os.getenv("OPENAI_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")

        llm = ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model=os.getenv("CHAT_MODEL", "glm-4-flash"),
            temperature=0.3,
            streaming=False,
            timeout=120,
            max_retries=2,
        )

        # 将 final_docs 包装成临时 retriever
        from langchain_community.vectorstores import Chroma
        
        temp_vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.retriever.vectorstore.embedding_function,
            collection_name="temp_generated",
        )
        temp_retriever = temp_vectorstore.as_retriever()
        
        # 构建新的 chain
        temp_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=temp_retriever,
            chain_type_kwargs={"prompt": QUESTION_PROMPT},
            return_source_documents=True,
        )

        result = temp_chain.invoke({"query": query})
        return {
            "result": result.get("result", ""),
            "source_documents": result.get("source_documents", []),
        }

    def ask(self, question: str) -> dict:
        """
        提问。

        参数:
            question: 用户问题

        返回:
            {
                "answer": str,
                "sources": List[str],
                "original_query": str,
                "rewritten_query": str,
                "rerank_info": dict,
                "validator_info": dict,
            }
        """
        # Step 1: Query Rewrite
        rewritten_query = self.query_rewriter.rewrite(question)

        # Step 2: 检索并重排序
        final_docs, rerank_info = self._retrieve_and_rerank(rewritten_query)

        if not final_docs:
            return {
                "answer": "没有找到相关论文内容。",
                "sources": [],
                "original_query": question,
                "rewritten_query": rewritten_query,
                "rerank_info": rerank_info,
                "validator_info": {"enabled": False, "error": "No documents"},
            }

        # Step 3: 生成答案
        gen_result = self._generate_with_docs(rewritten_query, final_docs)
        answer = gen_result["result"]
        answer = "".join(ch for ch in answer if ord(ch) < 65536)
        source_docs = gen_result["source_documents"]

        # Step 4: Citation Validation (如果启用)
        validator_info = {"enabled": False}
        if self.enable_validator and self.validator:
            validation_result = self.validator.validate(rewritten_query, answer, source_docs)
            validator_info = {
                "enabled": True,
                "faithfulness_score": validation_result.faithfulness_score,
                "unsupported_claims": validation_result.unsupported_claims,
                "supported_claims": validation_result.supported_claims,
                "needs_retry": validation_result.needs_retry,
                "retry_reason": validation_result.retry_reason,
            }
            
            # 如果需要重新检索,触发重试
            if validation_result.needs_retry:
                print(f"[VALIDATOR] 触发重新检索: {validation_result.retry_reason}")
                # 这里可以实现重新检索逻辑,暂时返回原答案
                answer = f"{answer}\\n\\n⚠️ 注意: 答案验证发现部分声明缺乏来源支持,建议重新检索。"

        # 格式化引用来源
        source_refs = []
        for doc in source_docs:
            title = doc.metadata.get("paper_title", "Unknown")
            source_refs.append(f"  - [{title}]")

        return {
            "answer": answer,
            "sources": source_refs,
            "original_query": question,
            "rewritten_query": rewritten_query,
            "rerank_info": rerank_info,
            "validator_info": validator_info,
        }

    def ask_streaming(self, question: str, callback=None):
        """
        流式提问(适合 Web 界面实时显示)。
        """
        api_key = os.getenv("OPENAI_API_KEY", "")
        base_url = os.getenv("OPENAI_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")

        llm = ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model=os.getenv("CHAT_MODEL", "glm-4-flash"),
            temperature=0.3,
            streaming=False,
            timeout=120,
            max_retries=2,
        )

        # Query Rewrite
        rewritten_query = self.query_rewriter.rewrite(question)

        # 检索并重排序
        final_docs, rerank_info = self._retrieve_and_rerank(rewritten_query)

        # 构建临时 chain
        from langchain_community.vectorstores import Chroma
        
        temp_vectorstore = Chroma.from_documents(
            documents=final_docs,
            embedding=self.retriever.vectorstore.embedding_function,
            collection_name="temp_stream",
        )
        temp_retriever = temp_vectorstore.as_retriever()
        
        temp_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=temp_retriever,
            chain_type_kwargs={"prompt": QUESTION_PROMPT},
            return_source_documents=True,
        )

        full_answer = ""
        for chunk in temp_chain.stream({"query": rewritten_query}):
            text = chunk.get("result", "")
            full_answer += text
            if callback:
                callback(text)

        sources = temp_chain.invoke({"query": rewritten_query}).get("source_documents", [])
        source_refs = []
        for doc in sources:
            title = doc.metadata.get("paper_title", "Unknown")
            source_refs.append(f"  - [{title}]")

        return {
            "answer": full_answer,
            "sources": source_refs,
            "original_query": question,
            "rewritten_query": rewritten_query,
            "rerank_info": rerank_info,
        }


def create_chatbot(retriever) -> RAGChatbot:
    """便捷函数: 创建 RAG 聊天机器人"""
    return RAGChatbot(retriever=retriever)