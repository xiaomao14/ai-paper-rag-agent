import pytest
import os
from src.vector_store import VectorStoreManager


class TestVectorStore:
    @pytest.fixture
    def vstore(self):
        return VectorStoreManager(persist_dir='storage/chroma_db')

    def test_get_retriever(self, vstore):
        retriever = vstore.get_retriever(k=3)
        results = retriever.invoke('multi-agent reinforcement learning')
        assert len(results) == 3

    def test_search(self, vstore):
        docs = vstore.search('what is an agent', k=3)
        assert len(docs) == 3
        for doc in docs:
            assert len(doc.page_content) > 0
            assert 'paper_title' in doc.metadata

    def test_embedding_dimension(self, vstore):
        from src.vector_store import VectorStoreManager
        import os
        from dotenv import load_dotenv
        load_dotenv()
        api_key = os.getenv('OPENAI_API_KEY', '')
        base_url = os.getenv('OPENAI_BASE_URL', 'https://open.bigmodel.cn/api/paas/v4')
        from langchain_openai import OpenAIEmbeddings
        emb = OpenAIEmbeddings(api_key=api_key, base_url=base_url, model='embedding-2')
        vec = emb.embed_query('test')
        assert len(vec) == 1024
