# 智能学业问答系统 (Intelligent Academic Q&A System)

基于RAG的高校智能学业问答系统，使用FastAPI + LangChain + Chroma + 通义千问构建。

## 系统架构

```
用户提问 → 问题改写 → 意图识别 → 多路召回(向量+BM25) → 重排(BGE Reranker) → LLM生成 → 流式返回
```

## 项目结构

```
rag_0319/
├── app/                              # 主应用包
│   ├── __init__.py
│   ├── main.py                       # FastAPI入口
│   ├── core/                         # 核心模块
│   │   ├── __init__.py
│   │   ├── logger.py                # 日志工厂
│   │   ├── exceptions.py            # 异常工厂
│   │   ├── config.py                # 配置工厂
│   │   └── database.py              # 数据库工厂
│   ├── models/                       # 数据模型
│   │   └── __init__.py
│   ├── services/                     # 业务服务
│   │   └── __init__.py
│   ├── api/                          # API路由
│   │   └── __init__.py
│   ├── agents/                       # 智能体
│   │   └── __init__.py
│   ├── middleware/                    # 中间件
│   │   ├── __init__.py
│   │   ├── exception_handler.py     # 异常处理
│   │   └── request_logging.py       # 请求日志
│   └── utils/                        # 工具函数
│       └── __init__.py
├── config/                           # 配置文件
│   └── config.yaml
├── retrieval/                        # 检索模块（原有）
├── templates/                        # 前端模板
├── knowledge_base/                   # 知识库
├── vectorstore/                      # 向量库
├── data/                             # 数据目录
├── logs/                             # 日志目录
├── tests/                            # 测试
├── scripts/                          # 脚本
├── requirements.txt
├── .env.example
└── README.md
```

## 核心组件

| 组件 | 技术选型 | 说明 |
|------|---------|------|
| Web框架 | FastAPI + Uvicorn | 流式问答、文件上传、溯源预览 |
| LLM | 通义千问 (qwen-turbo) | 问题改写、意图分类、HyDE、最终回答 |
| Embedding | BGE-base-zh-v1.5 | 本地向量化，支持CPU/GPU |
| Reranker | BGE-reranker-base | 交叉编码重排，提升精度 |
| 向量库 | ChromaDB | 持久化向量存储，支持元数据过滤 |
| 检索策略 | 混合检索 | 向量检索 + BM25 关键词检索融合 |
| 缓存 | 分层缓存 | 查询改写、意图识别、多查询、HyDE 四层缓存 |
| 日志 | 日志工厂 | 统一日志管理，支持JSON格式 |
| 异常 | 异常工厂 | 统一异常处理，错误码体系 |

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
python app/main.py

# 或使用 uvicorn
uvicorn app.main:app --host 127.0.0.1 --port 8089 --reload
```

访问 http://127.0.0.1:8089 进入聊天页面。

## API接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/` | 聊天主页面 |
| GET | `/debug` | 调试页面 |
| POST | `/chat/stream` | 流式问答接口 |
| POST | `/upload` | 上传文档入库 |
| POST | `/reindex` | 全量重建向量库 |
| POST | `/source/preview` | 原文溯源预览 |
| GET | `/system/cache/stats` | 查看缓存命中率 |
| POST | `/system/cache/clear` | 清空检索缓存 |
| GET | `/clear_history` | 清空对话历史 |

## 技术栈

- Python 3.10+
- FastAPI / Uvicorn
- LangChain / LangChain-Community / LangChain-Chroma
- ChromaDB
- PyTorch / Transformers
- 通义千问 (DashScope API)
- SQLAlchemy (数据库ORM)
