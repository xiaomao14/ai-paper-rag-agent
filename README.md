# AI Paper RAG Assistant

基于 RAG（检索增强生成）的多Agent方向论文智能问答系统。上传/导入论文 PDF 后，可以用自然语言提问，AI 会基于论文内容给出带引用来源的回答。

![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)
![LangChain](https://img.shields.io/badge/LangChain-0.2+-green.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-purple.svg)

---

## ✨ 功能特点

- **智能问答**：基于 RAG 架构，回答附带引用来源，有据可查
- **批量导入**：支持从 arXiv 自动下载论文，或手动上传 PDF
- **向量检索**：使用 ChromaDB + 智谱 Embedding 模型，语义匹配精准
- **Web 界面**：简洁的聊天式界面，开箱即用
- **模块化设计**：PDF 解析、向量存储、RAG 链各司其职

## 🛠 技术栈

| 组件 | 技术 | 作用 |
|------|------|------|
| 框架 | LangChain | RAG 流水线编排 |
| 向量库 | ChromaDB | 语义向量存储与检索 |
| LLM | 智谱 GLM-4 Flash | 答案生成 |
| Embedding | 智谱 embedding-2 (1024维) | 文本向量化 |
| Web | FastAPI + 原生 HTML/JS | API 服务与前端 |
| PDF | pypdf | 论文解析 |

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API Key

复制 `.env.example` 为 `.env`，填入你的智谱 AI API Key：

```bash
cp .env.example .env
```

编辑 `.env` 文件：

```env
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://open.bigmodel.cn/api/paas/v4
CHAT_MODEL=glm-4-flash
```

> **获取 API Key**：前往 [智谱开放平台](https://open.bigmodel.cn/) 注册并创建 API Key，新用户有免费额度。

### 3. 下载论文（可选）

```bash
# 下载 AI Agent 方向的 50 篇论文
python download_papers.py --category agent --top 50

# 或按关键词搜索
python download_papers.py --query "multi-agent reinforcement learning" --top 20
```

### 4. 初始化（解析 + 向量化）

```bash
python init.py
```

这会：
- 读取 `papers/` 目录下所有 PDF
- 解析文本并分段（chunk_size=500）
- 向量化后存入 ChromaDB

### 5. 启动服务

```bash
# Windows：双击运行
start_server.bat

# 或手动启动
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

浏览器访问 [http://localhost:8000](http://localhost:8000) 开始提问。

## 📁 项目结构

```
ai-paper-rag-agent/
├── main.py                 # FastAPI 后端入口
├── app.py                  # （备用）Streamlit 界面
├── start_server.bat        # Windows 一键启动
├── download_papers.py      # arXiv 论文下载工具
├── init.py                 # 一键初始化脚本
├── requirements.txt        # Python 依赖
├── .env.example            # 环境变量模板
├── README.md               # 项目说明
├── src/
│   ├── pdf_processor.py    # PDF 解析与文本分段
│   ├── vector_store.py     # 向量数据库管理
│   └── rag_chain.py        # RAG 问答核心逻辑
├── templates/
│   └── index.html          # 前端页面
├── tests/
│   ├── test_pdf_processor.py # PDF 解析测试
│   └── test_vector_store.py  # 向量存储测试
├── papers/                 # 论文 PDF 存放目录
└── storage/                # ChromaDB 向量库（自动生成）
```

## ⚙ 核心参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| chunk_size | 500 | 每段文本最大字符数 |
| chunk_overlap | 50 | 相邻段落重叠字符数 |
| k (检索数量) | 5 | 每次检索返回的段落数 |
| temperature | 0.3 | LLM 创造性（越低越稳定） |
| embedding_model | embedding-2 | 智谱 Embedding 模型 |
| chat_model | glm-4-flash | 智谱对话模型 |

## ❓ 常见问题

### Q: 回答很慢怎么办？
A: 正常响应时间 15-30 秒，取决于检索范围和 API 速度。可以减小 `k` 值加速。

### Q: 如何添加更多论文？
A: 把 PDF 放入 `papers/` 目录，重新运行 `python init.py`。

### Q: 可以用其他 LLM 吗？
A: 可以。修改 `.env` 中的 `OPENAI_BASE_URL` 和 `CHAT_MODEL` 即可兼容任何 OpenAI 兼容接口。

## 🔮 扩展方向

- [ ] 支持多轮对话（ConversationBufferMemory）
- [ ] 添加 Reranker 提升检索精度
- [ ] 支持 Word/PPT 格式
- [ ] 部署到云服务器（Cloudflare Tunnel）
- [ ] 添加用户认证和权限管理

## 📄 License

MIT License