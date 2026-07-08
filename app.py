import os
import streamlit as st
from pathlib import Path

from src.vector_store import VectorStoreManager
from src.rag_chain import create_chatbot

st.set_page_config(page_title="AI 论文问答助手", page_icon="📄", layout="wide")


def get_chatbot():
    if "chatbot" not in st.session_state:
        papers_dir = "papers"
        storage_dir = "storage/chroma_db"
        pdf_files = list(Path(papers_dir).glob("*.pdf")) if Path(papers_dir).exists() else []
        if not pdf_files:
            st.error(f"未在 {papers_dir}/ 目录找到 PDF 文件")
            return None, 0
        vstore = VectorStoreManager(persist_dir=storage_dir)
        retriever = vstore.get_retriever(k=5)
        st.session_state.chatbot = create_chatbot(retriever)
        st.session_state.vstore = vstore
        st.session_state.pdf_count = len(pdf_files)
    return st.session_state.chatbot, st.session_state.pdf_count


def main():
    st.title("AI 论文问答助手")
    st.markdown("**基于 RAG 的多Agent方向论文智能问答系统**")
    st.markdown("上传的论文会自动索引，你可以用自然语言提问任何问题。")

    chatbot, pdf_count = get_chatbot()
    if not chatbot:
        return

    with st.sidebar:
        st.header("系统状态")
        st.success(f"已索引 {pdf_count} 篇论文")
        st.info("输入问题开始提问")
        st.divider()
        st.header("上传论文")
        uploaded = st.file_uploader("选择 PDF 文件", type=["pdf"], accept_multiple_files=True)
        if uploaded:
            for file in uploaded:
                save_path = os.path.join("papers", file.name)
                with open(save_path, "wb") as f:
                    f.write(file.read())
                st.success(f"已保存: {file.name}")
            if st.button("重新索引所有论文"):
                rebuild_index()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg:
                with st.expander("引用来源"):
                    for src in msg["sources"]:
                        st.markdown(src)

    if prompt := st.chat_input("输入你的问题..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.status("正在检索论文并生成答案...", expanded=True) as status:
                status.update(label="正在检索论文...")
                try:
                    result = chatbot.ask(prompt)
                    answer = result["answer"]
                    sources = result["sources"]
                    st.markdown(answer)
                    with st.expander("引用来源"):
                        for src in sources:
                            st.markdown(src)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    })
                except Exception as e:
                    import traceback
                    st.error(f"回答失败: {e}")
                    st.code(traceback.format_exc())


def rebuild_index():
    from src.pdf_processor import PaperProcessor
    processor = PaperProcessor(chunk_size=500)
    documents = processor.load_batch("papers")
    vstore = VectorStoreManager(persist_dir="storage/chroma_db")
    vstore.add_documents(documents)
    if "chatbot" in st.session_state:
        del st.session_state.chatbot
        del st.session_state.vstore
    st.success("向量库重建完成！请刷新页面。")


if __name__ == "__main__":
    main()