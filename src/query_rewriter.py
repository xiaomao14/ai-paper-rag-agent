"""Query Rewrite 模块

功能:
1. 使用 LLM 对用户原始查询进行优化
2. 将模糊/简略的问题改写为更适合向量检索的形式
3. 保留原始查询和改写后的查询

Query Rewrite 流水线:
原始用户问题
    ↓
Query Rewriter (LLM)
    ↓
优化后的检索 query
    ↓
Retriever 检索
"""

import os
from typing import Optional

from dotenv import load_dotenv

# 尝试导入 ChatOpenAI
try:
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import ChatPromptTemplate

    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

load_dotenv()

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一个检索优化专家。用户想从论文库中查找资料,但他的问题可能不够精确。

你的任务是将用户的问题改写成一个**更适合向量检索**的查询语句。

要求:
1. 保持原意不变
2. 补充专业术语和同义词(例如"强化学习"→"reinforcement learning, RL")
3. 如果是简略提问,补全为完整的问题
4. 用中文回答,不要添加额外解释
5. 如果原问题已经很清晰,保持原样即可

只输出改写后的查询语句,不要输出任何其他内容。"""),
    ("human", "{query}"),
])


class QueryRewriter:
    def __init__(self):
        # 不联网了，直接跳过 LLM，只做简单的关键词增强
        self.llm = None
        print("[INFO] Query Rewiter: 未连接 LLM，使用原始查询")

    def rewrite(self, query: str) -> str:
        """降级模式：直接返回原始查询（不做 LLM 重写）"""
        # 如果想简单增强，可以加关键词：
        # 例如："多智能体" -> "multi-agent, MAS, Multi-Agent System"
        enhanced_queries = {
            "强化学习": "reinforcement learning, RL, Markov decision process",
            "多智能体": "multi-agent, MAS, Multi-Agent System",
            "RAG": "Retrieval-Augmented Generation, 检索增强生成",
            "向量": "vector, embedding, semantic search",
        }

        # 简单关键词增强
        for key, enhancement in enhanced_queries.items():
            if key in query:
                if enhancement not in query:
                    query += f" ({enhancement})"
                break

        return query


def create_query_rewriter() -> QueryRewriter:
    return QueryRewriter()