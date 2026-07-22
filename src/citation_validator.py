"""Citation Validator 引用验证模块

功能:
1. 验证 LLM 生成的答案中每个关键结论是否有对应来源
2. 计算 faithfulness_score (忠实度分数)
3. 检测 unsupported_claims (无来源支持的声明)
4. 高风险错误时触发重新检索

验证流水线:
LLM 生成答案 + 检索文档
    ↓
[Citation Validator] 逐句验证
    ↓
输出: {faithfulness_score, unsupported_claims}
    ↓
如果高风险 → 触发重新检索
"""

import os
import json
from typing import List, Dict, Optional
from dataclasses import dataclass, field

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document

load_dotenv()


@dataclass
class CitationValidationResult:
    """引用验证结果"""
    faithfulness_score: float = 0.0
    unsupported_claims: List[Dict] = field(default_factory=list)
    supported_claims: List[Dict] = field(default_factory=list)
    needs_retry: bool = False
    retry_reason: str = ""
    validated: bool = True


class CitationValidator:
    """
    引用验证器: 检查 LLM 答案中的每个结论是否有对应来源
    """

    def __init__(self, max_retries: int = 2):
        self.max_retries = max_retries
        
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
        
        self._build_validation_prompt()

    def _build_validation_prompt(self):
        from langchain_core.prompts import ChatPromptTemplate
        
        self.validation_prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个学术引用验证专家。

任务: 验证给定答案中的每个关键结论是否有对应的来源支持。

验证规则:
1. 将答案拆分为独立的声明(claims)
2. 对每个声明,检查是否在提供的论文内容中有明确依据
3. 如果声明来自论文内容,标记为 supported 并记录来源
4. 如果声明无法在论文中找到依据,标记为 unsupported
5. 计算 faithfulness_score: supported_claims / total_claims * 100

评分标准:
- 90-100分: 高忠实度
- 70-89分: 中等忠实度
- 50-69分: 低忠实度
- <50分: 危险,需要重新检索

高风险判定:
- faithfulness_score < 60
- 存在超过3个 unsupported claims

要求:
1. 只输出 JSON 格式
2. JSON 结构: {"faithfulness_score": 数字, "unsupported_claims": [...], "supported_claims": [...], "needs_retry": true/false, "retry_reason": "原因"}"""),
            ("human", "用户问题: {question}\n\nLLM 生成的答案:\n{answer}\n\n---\n检索到的论文内容:\n{context}\n---\n\n请验证答案中的每个关键结论是否有对应来源。"),
        ])

    def validate(self, question: str, answer: str, documents: List[Document]) -> CitationValidationResult:
        if not answer or not documents:
            return CitationValidationResult(
                faithfulness_score=0.0,
                unsupported_claims=[],
                supported_claims=[],
                needs_retry=True,
                retry_reason="缺少答案或文档",
                validated=False,
            )
        
        context = ""
        for i, doc in enumerate(documents):
            title = doc.metadata.get("paper_title", "Unknown")
            context += f"[{i+1}] [{title}]\n{doc.page_content[:500]}\n\n"
        
        try:
            chain = self.validation_prompt | self.llm
            response = chain.invoke({
                "question": question,
                "answer": answer,
                "context": context,
            })
            
            content = response.content.strip()
            # Clean markdown code blocks
            if '`' in content:
                parts = content.split('`')
                for part in parts:
                    if '{' in part:
                        content = part
                        break
            
            data = json.loads(content)
            
            result = CitationValidationResult(
                faithfulness_score=float(data.get("faithfulness_score", 0)),
                unsupported_claims=data.get("unsupported_claims", []),
                supported_claims=data.get("supported_claims", []),
                needs_retry=bool(data.get("needs_retry", False)),
                retry_reason=data.get("retry_reason", ""),
                validated=True,
            )
            
            print(f"[VALIDATOR] Faithfulness Score: {result.faithfulness_score:.0f}/100")
            print(f"  - Supported: {len(result.supported_claims)} claims")
            print(f"  - Unsupported: {len(result.unsupported_claims)} claims")
            print(f"  - Needs Retry: {result.needs_retry}")
            
            return result
            
        except Exception as e:
            print(f"[WARN] Citation validation failed: {e}")
            return CitationValidationResult(
                faithfulness_score=0.0,
                unsupported_claims=[],
                supported_claims=[],
                needs_retry=False,
                validated=False,
            )


def create_citation_validator(max_retries: int = 2) -> CitationValidator:
    return CitationValidator(max_retries=max_retries)