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
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()


# Query Rewrite 专用 Prompt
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
    """Query 改写器: 将用户问题优化为更适合检索的形式"""

    def __init__(self):
        """初始化 LLM"""
        api_key = os.getenv("OPENAI_API_KEY", "")
        base_url = os.getenv("OPENAI_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")

        self.llm = ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model=os.getenv("CHAT_MODEL", "glm-4-flash"),
            temperature=0.0,
            streaming=False,
            timeout=30,
            max_retries=1,
        )

        self.rewrite_chain = REWRITE_PROMPT | self.llm

    def rewrite(self, query: str) -> str:
        """
        改写查询语句。

        参数:
            query: 用户原始问题

        返回:
            优化后的检索查询语句
        """
        try:
            response = self.rewrite_chain.invoke({"query": query})
            rewritten = response.content.strip()
            rewritten = rewritten.strip('\"').strip("'")
            return rewritten
        except Exception as e:
            print(f"[WARN] Query rewrite failed: {e}, using original query")
            return query


def create_query_rewriter() -> QueryRewriter:
    """便捷函数: 创建 Query 改写器"""
    return QueryRewriter()