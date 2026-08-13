# 智能学业问答系统 (Intelligent Academic Q&A System)

基于 RAG（检索增强生成）的高校智能学业问答系统，使用 FastAPI + LangChain + Chroma + 通义千问构建。

## 系统架构

```
用户提问 → 问题改写 → 意图识别 → 多路召回(向量+BM25) → 重排(BGE Reranker) → LLM生成 → 流式返回
```

### 核心组件

| 组件 | 技术选型 | 说明 |
|------|---------|------|
| Web 框架 | FastAPI + Uvicorn | 流式问答、文件上传、溯源预览 |
| LLM | 通义千问 (qwen-turbo) | 问题改写、意图分类、HyDE、最终回答 |
| Embedding | BGE-base-zh-v1.5 | 本地向量化，支持 CPU/GPU |
| Reranker | BGE-reranker-base | 交叉编码重排，提升精度 |
| 向量库 | ChromaDB | 持久化向量存储，支持元数据过滤 |
| 检索策略 | 混合检索 | 向量检索 + BM25 关键词检索融合 |
| 缓存 | 分层缓存 | 查询改写、意图识别、多查询、HyDE 四层缓存 |

### 检索增强策略

- **Multi-Query**：将一个问题扩展为多个检索问法，提高召回率
- **HyDE**：生成假设答案摘要参与向量检索，适配语义不一致材料
- **Hybrid Search**：向量召回 + BM25 关键词召回融合打分
- **Rerank**：BGE 交叉编码器对候选片段精排
- **意图识别**：自动识别学生手册/培养方案/对比/上传文档等意图

## 快速开始

### 1. 环境准备

```bash
# 克隆仓库
git clone https://github.com/you5948888-dev/IntelligentAcademicQA.git
cd IntelligentAcademicQA

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env，填入通义千问 API Key
# TONGYI_API_KEY=your-api-key-here
```

### 3. 准备模型文件

下载以下模型并放置到对应目录：

- `bge-base-zh-v1.5/`：[BAAI/bge-base-zh-v1.5](https://huggingface.co/BAAI/bge-base-zh-v1.5)
- `bge-reranker-base/`：[BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base)

### 4. 构建知识库

```bash
# 将文档放入 knowledge_base/ 目录，然后执行全量建库
python indexing.py
```

### 5. 启动服务

```bash
# 开发模式
python app.py

# 或使用 uvicorn
uvicorn app:app --host 127.0.0.1 --port 8089 --reload
```

访问 http://127.0.0.1:8089 进入聊天页面。

## Docker 部署

```bash
# 构建并启动
docker compose up -d

# 查看日志
docker compose logs -f

# 停止
docker compose down
```

## 配置文件说明

| 文件 | 说明 |
|------|------|
| `.env.example` | 环境变量模板，复制为 `.env` 后填入真实值 |
| `config.yaml` | 应用配置（模型、检索参数、切块、缓存等） |
| `requirements.txt` | Python 依赖清单 |
| `Dockerfile` | Docker 镜像构建文件 |
| `docker-compose.yml` | Docker Compose 编排配置 |

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/` | 聊天主页面 |
| GET | `/debug` | 调试页面（检索参数、候选片段、耗时） |
| POST | `/chat/stream` | 流式问答接口 |
| POST | `/upload` | 上传文档入库 |
| POST | `/reindex` | 全量重建向量库 |
| POST | `/source/preview` | 原文溯源预览 |
| GET | `/system/cache/stats` | 查看缓存命中率 |
| POST | `/system/cache/clear` | 清空检索缓存 |
| GET | `/clear_history` | 清空对话历史 |

## 项目结构

```
rag_0319/
├── app.py                    # FastAPI Web 入口
├── indexing.py               # 知识库构建与文档入库
├── rag_eval_cache.py         # 流式问答封装
├── rag.py                    # 命令行测试入口
├── retrieve.py               # 检索模块门面
├── table_extractor.py        # PDF 表格提取
├── upload_service.py         # 文件上传服务
├── source_preview_service.py # 原文溯源服务
├── retrieval/                # 检索核心模块
│   ├── pipeline.py           # 检索与生成主流程
│   ├── search.py             # 检索算法（向量/BM25/混合/重排）
│   ├── intent.py             # 意图识别
│   ├── query_expansion.py    # 查询扩展（Multi-Query/HyDE）
│   ├── cache_manager.py      # 分层缓存管理
│   ├── formatting.py         # 结果格式化
│   ├── constants.py          # 常量配置
│   └── timing.py             # 耗时统计
├── templates/                # 前端页面
├── bge-base-zh-v1.5/         # Embedding 模型
├── bge-reranker-base/        # Reranker 模型
├── knowledge_base/           # 知识库文档
├── vectorstore/              # Chroma 向量库
├── .env.example              # 环境变量模板
├── config.yaml               # 应用配置
├── requirements.txt          # 依赖清单
├── Dockerfile                # Docker 构建
└── docker-compose.yml        # Docker 编排
```

## 技术栈

- Python 3.10+
- FastAPI / Uvicorn
- LangChain / LangChain-Community / LangChain-Chroma
- ChromaDB
- PyTorch / Transformers
- 通义千问 (DashScope API)
