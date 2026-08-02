我来帮你！**直接把下面的全部内容复制到 README.md 文件中**，不用自己动手写！

---

## 📋 请全选并复制以下内容：

```markdown
# AI Paper RAG Assistant v2.0

**基于 RAG（检索增强生成）的多 Agent 方向论文智能问答系统**

> ⚠️ **项目状态**：核心功能已基本可用，部分高级模块（Rerank、Citation Validator）正在调试中。见[开发进展](#开发进展)。

![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)
![LangChain](https://img.shields.io/badge/LangChain-0.2+-green.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-purple.svg)

---

## ✨ 功能特点

- **智能问答**：基于 RAG 架构，回答附带引用来源，有据可查
- **批量导入**：支持从 arXiv 自动下载论文，或手动上传 PDF
- **向量检索**：使用 ChromaDB + Embedding 模型，语义匹配精准
- **Web 界面**：Streamlit 聊天式界面，开箱即用
- **模块化设计**：PDF 解析、向量存储、RAG 链各司其职
- **Query Rewrite**：检索前优化用户查询（关键词增强）
- **Rerank**：LLM 二次精排检索结果（待修复中）
- **Citation Validator**：答案忠实度验证，发现错误自动重试（待修复中）

## 🛠 技术栈

| 组件 | 技术 | 状态 |
|------|------|------|
| 框架 | LangChain | ✅ 稳定 |
| 向量库 | ChromaDB | ✅ 稳定 |
| Embedding | 智谱 embedding-2 | ✅ 可用 |
| LLM | 智谱 GLM-4 Flash | ✅ 可用 |
| Web 界面 | Streamlit + FastAPI | ✅ 可用 |
| PDF 解析 | pypdf | ✅ 稳定 |
| Query Rewrite | LLM 优化查询 | ⚠️ 降级模式（关键词增强） |
| Rerank | LLM 打分重排序 | ⚠️ 调试中（prompt 变量不匹配） |
| Citation Validator | 答案忠实度验证 | ⚠️ 调试中（prompt 变量不匹配） |

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API Key

复制 `.env.example` 为 `.env`，填入你的 API Key：

```bash
copy .env.example .env
```

编辑 `.env` 文件：

```env
OPENAI_API_KEY=你的智谱API_KEY（确保无换行符）
OPENAI_BASE_URL=https://open.bigmodel.cn/api/paas/v4
CHAT_MODEL=glm-4-flash
EMBEDDING_MODEL=embedding-2
ENABLE_RERANK=True
ENABLE_CITATION_VALIDATOR=True
```

> ⚠️ **重要**：确保 `OPENAI_API_KEY` **没有**前导/尾随空格或换行符，否则 API 调用会失败！

### 3. 下载论文（可选）

```bash
# 下载 AI Agent 方向的 50 篇论文
python download_papers.py --category agent --top 50

# 或按关键词搜索
python download_papers.py --query "multi-agent reinforcement learning" --top 20
```

### 4. 初始化（解析 + 向量化）

```bash
# 先删除旧的向量库（首次运行或需要重新索引时）
Remove-Item storage\chroma_db -Recurse -Force

# 重新初始化
python init.py
```

这会：
- 读取 `papers/` 目录下所有 PDF
- 解析文本并分段（chunk_size=500）
- 向量化后存入 ChromaDB

> 💡 **注意**：向量化过程可能因 API 额度限制失败，如出现 `Error code: 429 - 余额不足`，请更换 API Key 或改用本地模型。

### 5. 启动服务

```bash
# Streamlit 图形界面（推荐）
streamlit run app.py

# 或 FastAPI 接口
python main.py
```

- Streamlit 访问：`http://localhost:8501`
- FastAPI 访问：`http://localhost:8000`

## 📁 项目结构

```
ai-paper-rag-agent/
├── main.py                 # FastAPI 后端入口
├── app.py                  # Streamlit 图形界面
├── start_server.bat        # Windows 一键启动
├── download_papers.py      # arXiv 论文下载工具
├── init.py                 # 一键初始化脚本（解析 + 向量化）
├── requirements.txt        # Python 依赖
├── .env.example            # 环境变量模板
├── README.md               # 项目说明
├── src/
│   ├── pdf_processor.py    # PDF 解析与文本分段
│   ├── vector_store.py     # 向量数据库管理
│   ├── rag_chain.py        # RAG 问答核心逻辑（含 Query Rewrite / Rerank / Validator）
│   ├── query_rewriter.py   # Query Rewrite 模块
│   ├── reranker.py         # Rerank 重排序模块
│   └── citation_validator.py # Citation Validator 验证模块
├── templates/
│   └── index.html          # FastAPI 前端页面
├── papers/                 # 论文 PDF 存放目录
├── storage/                # ChromaDB 向量库（自动生成）
└── tests/                  # 单元测试
```

## ⚙️ 核心参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| chunk_size | 500 | 每段文本最大字符数 |
| chunk_overlap | 50 | 相邻段落重叠字符数 |
| k (检索数量) | 5 | 每次检索返回的段落数 |
| temperature | 0.3 | LLM 创造性（越低越稳定） |
| embedding_model | embedding-2 | Embedding 模型 |
| chat_model | glm-4-flash | LLM 对话模型 |
| ENABLE_RERANK | True | 是否启用 Rerank |
| ENABLE_CITATION_VALIDATOR | True | 是否启用引用验证 |

## 📊 开发进展

### ✅ 已完成

- [x] PDF 解析与文本分段（3207+ chunks）
- [x] 向量存储与检索（ChromaDB）
- [x] Query Rewrite（关键词增强降级模式）
- [x] 基础 RAG 问答流水线
- [x] Streamlit 图形界面
- [x] API Key 异常处理与降级机制

### ⚠️ 待修复

- [ ] **Rerank prompt 修复**：`ChatPromptTemplate` 缺少 `score` 变量，导致评分全为 0
- [ ] **Citation Validator prompt 修复**：缺少 `faithfulness_score` 输入变量
- [x] **API Key 环境变量污染修复**：在 `vector_store.py` 中已添加强制清理
- [ ] 多轮对话支持（ConversationBufferMemory）

### 🔍 已知问题

| 问题 | 影响 | 解决方案 |
|------|------|----------|
| API Key 带换行符 | Embedding 调用失败 400 | 已在代码中添加清理逻辑 |
| Rerank 评分全为 0 | 重排序无效，返回原始顺序 | 修复 prompt 模板变量 |
| Citation Validator 验证失败 | 验证模块报错 | 修复 prompt 模板变量 |

## ❓ 常见问题

### Q: 回答很慢怎么办？

A: 正常响应时间 15-30 秒，取决于检索范围和 API 速度。可以：
- 调小 `k` 值（减少检索文档数）
- 禁用 Rerank（`ENABLE_RERANK=False`）
- 使用本地模型（Ollama）代替云端 API

### Q: 没有找到相关信息？

A: RAG 系统**只基于论文内容回答**。如果论文中没有相关内容，系统诚实地告知"没有找到"——这是正确行为，不是故障！

### Q: 如何添加更多论文？

A: 把 PDF 放入 `papers/` 目录，重新运行 `python init.py`（注意重新向量化可能消耗 API 额度）。

### Q: 可以用其他 LLM 吗？

A: 可以！修改 `.env` 中的 `OPENAI_BASE_URL` 和 `CHAT_MODEL` 即可兼容任何 OpenAI 兼容接口（如 Ollama 本地模型）。

## 🔮 扩展方向

- [x] Query Rewrite（降级模式可用）
- [ ] Rerank（待修复）
- [ ] Citation Validator（待修复）
- [ ] 支持多轮对话（ConversationBufferMemory）
- [ ] 添加 WebSockets 流式输出
- [ ] 支持多种 PDF 解析器（PDFPlumber, pdfminer）
- [ ] 添加用户认证和权限管理
- [ ] 部署到云服务器

## 📄 License

MIT License