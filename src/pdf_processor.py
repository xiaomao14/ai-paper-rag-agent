"""PDF 解析和文本分段模块

功能:
1. 从 PDF 文件提取纯文本
2. 将长文本分割成合适的段落(chunk)
3. 每个 chunk 保留元数据(标题、页码、来源论文)

文本分段策略:
- 使用 RecursiveCharacterTextSplitter
- chunk_size=500 字符, chunk_overlap=50 字符
- 保证段落完整性(按段落分割,不在句子中间切断)
"""

import os
from pathlib import Path
from typing import List, Dict, Optional

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


class PaperProcessor:
    """论文处理器: 解析 PDF -> 分段 -> 返回 Document 列表"""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 100):
        """
        参数:
            chunk_size: 每个 chunk 的最大字符数
            chunk_overlap: 相邻 chunk 的重叠字符数(保证上下文连贯)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", "。", " ", ""],
        )

    def load_pdf(self, pdf_path: str, paper_title: str = "") -> List:
        """
        加载单个 PDF 文件并分段。

        参数:
            pdf_path: PDF 文件路径
            paper_title: 论文标题(用于元数据)

        返回:
            LangChain Document 对象列表
        """
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        # 为每个 page 添加元数据
        for doc in documents:
            if not paper_title:
                paper_title = Path(pdf_path).stem
            doc.metadata["source"] = pdf_path
            doc.metadata["paper_title"] = paper_title
            doc.metadata["total_pages"] = len(documents)

        # 分段
        chunks = self.splitter.split_documents(documents)

        # 过滤太短的 chunk（少于50字符的不要）
        chunks = [c for c in chunks if len(c.page_content.strip()) > 50]

        # 添加 chunk 级别的元数据
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i

        return chunks

    def load_batch(self, pdf_dir: str) -> List:
        """
        批量加载一个目录下的所有 PDF 文件。

        参数:
            pdf_dir: 包含 PDF 文件的目录

        返回:
            所有分段后的 Document 列表
        """
        all_chunks = []
        pdf_files = list(Path(pdf_dir).glob("*.pdf"))

        if not pdf_files:
            print(f"[WARN] 未在 {pdf_dir} 找到 PDF 文件")
            return all_chunks

        print(f"[INFO] 找到 {len(pdf_files)} 个 PDF 文件")

        for pdf_path in pdf_files:
            try:
                chunks = self.load_pdf(str(pdf_path))
                all_chunks.extend(chunks)
                print(f"  [OK] {pdf_path.name}: {len(chunks)} chunks")
            except Exception as e:
                print(f"  [ERROR] {pdf_path.name}: {e}")

        print(f"\n[SUMMARY] 总共 {len(all_chunks)} 个 chunks")
        return all_chunks


def process_papers(pdf_dir: str = "papers", chunk_size: int = 500) -> List:
    """便捷函数: 处理 papers 目录下的所有论文"""
    processor = PaperProcessor(chunk_size=chunk_size)
    return processor.load_batch(pdf_dir)

