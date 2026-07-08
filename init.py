"""一键初始化脚本

用法:
    python init.py

功能:
1. 扫描 papers/ 目录下的所有 PDF
2. 解析文本并分段
3. 向量化并存入 ChromaDB
"""

import os
import sys

from src.pdf_processor import PaperProcessor
from src.vector_store import VectorStoreManager


def main():
    print("=" * 60)
    print("  AI 论文问答助手 - 初始化")
    print("=" * 60)
    print()

    # 检查论文目录
    if not os.path.exists("papers"):
        print("[ERROR] papers/ 目录不存在")
        print("请先运行: python download_papers.py")
        sys.exit(1)

    pdf_files = [f for f in os.listdir("papers") if f.endswith(".pdf")]
    if not pdf_files:
        print("[ERROR] papers/ 目录中没有 PDF 文件")
        sys.exit(1)

    print(f"[OK] 找到 {len(pdf_files)} 个 PDF 文件")
    print()

    # 第1步: 解析 PDF
    print(">>> 第1步: 解析 PDF 并分段...")
    processor = PaperProcessor(chunk_size=500, chunk_overlap=50)
    documents = processor.load_batch("papers")

    if not documents:
        print("[ERROR] 没有成功解析任何文档")
        sys.exit(1)

    print(f"[OK] 生成了 {len(documents)} 个 chunks")
    print()

    # 第2步: 向量化
    print(">>> 第2步: 向量化并存储到 ChromaDB...")
    vstore = VectorStoreManager(persist_dir="storage/chroma_db")
    vstore.add_documents(documents)
    print()

    # 第3步: 验证
    print(">>> 第3步: 验证检索功能...")
    retriever = vstore.get_retriever(k=3)
    test_results = retriever.invoke("什么是多智能体强化学习?")
    print(f"[OK] 检索测试通过, 返回 {len(test_results)} 个相关文档")
    for doc in test_results:
        title = doc.metadata.get("paper_title", "Unknown")[:40]
        print(f"  - {title}")
    print()

    print("=" * 60)
    print("  初始化完成! 运行以下命令启动 Web 界面:")
    print("  streamlit run app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
