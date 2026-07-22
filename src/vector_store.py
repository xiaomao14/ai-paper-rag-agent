import os
from typing import List

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

load_dotenv()


class VectorStoreManager:
    def __init__(self, persist_dir="storage/chroma_db"):
        self.persist_dir = persist_dir
        self.embeddings = self._create_embeddings()
        self.vectorstore = None

    def _create_embeddings(self):
        api_key = os.getenv("OPENAI_API_KEY", "")
        base_url = os.getenv("OPENAI_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
        return OpenAIEmbeddings(
            api_key=api_key,
            base_url=base_url,
            model="embedding-2",
        )

    def add_documents(self, documents):
        print(f"[INFO] Vectorizing {len(documents)} documents...")
        batch_size = 50
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            print(f"  [Progress] {min(i + batch_size, len(documents))}/{len(documents)}")
            if self.vectorstore is None:
                self.vectorstore = Chroma.from_documents(
                    documents=batch,
                    embedding=self.embeddings,
                    persist_directory=self.persist_dir,
                    collection_name="agent_papers",
                )
            else:
                self.vectorstore.add_documents(batch)
        if self.vectorstore:
            self.vectorstore.persist()
        print(f"[OK] Saved {len(documents)} documents to {self.persist_dir}")

    def get_retriever(self, k=5):
        """
        获取检索器
        
        参数:
            k: 返回的文档数量 (默认5, Rerank模式下建议10)
        """
        if self.vectorstore is None:
            self.vectorstore = Chroma(
                persist_directory=self.persist_dir,
                collection_name="agent_papers",
                embedding_function=self.embeddings,
            )
        return self.vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": k})

    def search(self, query, k=5):
        """
        直接搜索
        
        参数:
            query: 搜索查询
            k: 返回数量
        """
        if self.vectorstore is None:
            self.vectorstore = Chroma(
                persist_directory=self.persist_dir,
                collection_name="agent_papers",
                embedding_function=self.embeddings,
            )
        return self.vectorstore.similarity_search(query, k=k)


def build_vector_store(persist_dir="storage/chroma_db"):
    return VectorStoreManager(persist_dir=persist_dir)