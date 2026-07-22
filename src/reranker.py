"""Rerank 重排序模块

功能:
1. 对向量检索返回的 top_k 结果进行二次精排
2. 使用 Cross-Encoder 风格的 LLM 打分
3. 保留原始检索分数和重排序后的分数

Pipeline:
用户查询
    ↓
向量检索 (top_k=10)
    ↓
Reranker 重新打分排序
    ↓
Top_k=3 送给 LLM
"""

import os
import json
from typing import List, Tuple
from dataclasses import dataclass, field

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document

load_dotenv()


@dataclass
class RerankResult:
    """单次重排序结果"""
    original_docs: List[Document] = field(default_factory=list)
    reranked_docs: List[Document] = field(default_factory=list)
    scores: List[Tuple[int, float]] = field(default_factory=list)
    enabled: bool = True


class CrossEncoderReranker:
    """
    基于 LLM 的 Cross-Encoder 风格 Reranker
    
    原理: 将 (query, doc) 配对送入 LLM 打分,
    比向量检索的余弦相似度更精准
    """

    def __init__(self, top_k: int = 10, final_k: int = 3):
        """
        参数:
            top_k: 向量检索返回的候选数量
            final_k: 重排后最终选择的数量
        """
        self.top_k = top_k
        self.final_k = final_k
        
        # 初始化 LLM (用于打分)
        api_key = os.getenv("OPENAI_API_KEY", "")
        base_url = os.getenv("OPENAI_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
        
        self.llm = ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model=os.getenv("CHAT_MODEL", "glm-4-flash"),
            temperature=0.0,
            streaming=False,
            timeout=60,
            max_retries=1,
        )
        
        # Rerank Prompt
        self._build_rerank_prompt()

    def _build_rerank_prompt(self):
        """构建打分 Prompt"""
        from langchain_core.prompts import ChatPromptTemplate
        
        self.rerank_prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个论文相关性评分专家。

任务: 判断给定论文段落与用户查询的相关程度。

评分标准 (0-10分):
- 0-2分: 完全不相关
- 3-5分: 部分相关,提到了一些关键词
- 6-8分: 比较相关,包含关键信息
- 9-10分: 高度相关,直接回答了问题

要求:
1. 只输出 JSON 格式: {"score": 数字}
2. 不要输出任何其他内容
3. 评分要客观严格"""),
            ("human", "用户查询: {query}\n\n论文段落: {document}\n\n请打分:"),
        ])

    def _score_single(self, query: str, doc: Document) -> float:
        """
        对单个文档打分
        
        参数:
            query: 用户查询
            doc: 文档对象
            
        返回:
            0-10 的分数
        """
        try:
            chain = self.rerank_prompt | self.llm
            response = chain.invoke({"query": query, "document": doc.page_content})
            
            # 解析 JSON 响应
            content = response.content.strip()
            # 清理可能的 markdown 代码块
            if content.startswith('`'):
                content = content.split('`')[1]
                if content.startswith('json'):
                    content = content[4:]
            content = content.strip()
            
            data = json.loads(content)
            score = float(data.get("score", 0))
            return max(0, min(10, score))  # 限制在 0-10 范围内
            
        except Exception as e:
            print(f"[WARN] Rerank scoring failed for doc: {e}")
            return 0.0

    def rerank(self, query: str, documents: List[Document]) -> RerankResult:
        """
        对文档列表进行重排序
        
        参数:
            query: 用户查询
            documents: 向量检索返回的文档列表
            
        返回:
            RerankResult 对象,包含重排序后的文档和分数
        """
        if not documents:
            return RerankResult(enabled=False)
        
        original_count = len(documents)
        
        # 并行打分 (实际是串行调用 LLM)
        scored_docs = []
        for i, doc in enumerate(documents):
            score = self._score_single(query, doc)
            scored_docs.append((i, score, doc))
        
        # 按分数降序排序
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # 取前 final_k 个
        top_docs = [(rank, score, doc) for rank, (_, score, doc) in enumerate(scored_docs[:self.final_k])]
        
        # 构建结果
        reranked_result = RerankResult(
            original_docs=documents,
            reranked_docs=[doc for _, _, doc in top_docs],
            scores=[(rank, score) for rank, score, _ in top_docs],
            enabled=True,
        )
        
        print(f"[RERANK] 从 {original_count} 个候选中精选 {self.final_k} 个")
        for rank, (idx, score, _) in enumerate(scored_docs[:self.final_k]):
            title = scored_docs[idx][2].metadata.get("paper_title", "Unknown")
            print(f"  #{rank+1}: [{title}] score={score:.1f}/10")
        
        return reranked_result


def create_reranker(top_k: int = 10, final_k: int = 3) -> CrossEncoderReranker:
    """便捷函数: 创建 Reranker"""
    return CrossEncoderReranker(top_k=top_k, final_k=final_k)