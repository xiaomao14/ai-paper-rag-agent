import os
import warnings
from typing import List, Optional

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings  # 新增抽象基类

load_dotenv()


class DummyEmbeddings(Embeddings):
    """降级用的虚拟嵌入：不联网，返回固定向量，用于测试启动"""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[0.1] * 1024 for _ in texts]

    def embed_query(self, text: str) -> List[float]:
        return [0.1] * 1024


class VectorStoreManager:
    def __init__(self, persist_dir="storage/chroma_db"):
        self.persist_dir = persist_dir
        self.embeddings = None
        self.vectorstore = None
        self.embedding_error = None

        # 尝试创建 embedding，失败时降级为虚拟 embedding
        try:
            self.embeddings = self._create_embeddings()
            print("[OK] Embedding 服务正常连接")
        except Exception as e:
            print(f"[WARN] Embedding 连接失败: {e}, 使用降级模式")
            self.embeddings = DummyEmbeddings()
            self.embedding_error = str(e)

    def _create_embeddings(self):
        # ⚠️ 紧急修复：强制设置新 API Key（临时代码，完成初始化后请删除）
        # 这行代码会覆盖任何污染的环境变量
        os.environ["OPENAI_API_KEY"] = "d29fc312ad5c4e28a9e170e96ebeb7a4.MLca3ueBahVAqkYY"
        print("⚡ 已强制设置新 Key 覆盖环境变量")

        api_key = os.getenv("OPENAI_API_KEY", "")
        base_url = os.getenv("OPENAI_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")

        # 检查 API Key 是否存在
        if not api_key:
            raise ValueError("OPENAI_API_KEY 未设置，请检查 .env 文件")

        return OpenAIEmbeddings(
            api_key=api_key,
            base_url=base_url,
            model="embedding-2",
            timeout=30,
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
        if self.vectorstore is None:
            self.vectorstore = Chroma(
                persist_directory=self.persist_dir,
                collection_name="agent_papers",
                embedding_function=self.embeddings,
            )
        return self.vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": k})

    def search(self, query, k=5):
        if self.vectorstore is None:
            self.vectorstore = Chroma(
                persist_directory=self.persist_dir,
                collection_name="agent_papers",
                embedding_function=self.embeddings,
            )
        return self.vectorstore.similarity_search(query, k=k)


def build_vector_store(persist_dir="storage/chroma_db"):
    return VectorStoreManager(persist_dir=persist_dir)