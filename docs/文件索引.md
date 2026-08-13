# 文件索引

本文档提供项目的完整文件索引，方便快速查找。

---

## 根目录文件

| 文件 | 说明 | 重要程度 |
|------|------|---------|
| `README.md` | 项目说明文档 | ⭐⭐⭐ |
| `CHANGELOG.md` | 版本更新日志 | ⭐⭐ |
| `requirements.txt` | Python依赖清单 | ⭐⭐⭐ |
| `.env.example` | 环境变量模板 | ⭐⭐⭐ |
| `.gitignore` | Git忽略配置 | ⭐⭐ |
| `config.yaml` | 应用配置文件 | ⭐⭐⭐ |
| `indexing.py` | 知识库索引脚本 | ⭐⭐⭐ |
| `app.py` | 原版应用入口（兼容） | ⭐⭐ |
| `main.py` | 原版启动入口（兼容） | ⭐⭐ |
| `rag.py` | RAG测试脚本 | ⭐⭐ |
| `retrieve.py` | 检索模块门面 | ⭐⭐ |
| `Dockerfile` | Docker构建文件 | ⭐⭐ |
| `docker-compose.yml` | Docker编排配置 | ⭐⭐ |

---

## app/ - 主应用包

### app/core/ - 核心模块

| 文件 | 说明 | 重要程度 |
|------|------|---------|
| `__init__.py` | 模块导出 | ⭐⭐ |
| `logger.py` | 日志工厂 | ⭐⭐⭐ |
| `exceptions.py` | 异常工厂 | ⭐⭐⭐ |
| `config.py` | 配置工厂 | ⭐⭐⭐ |
| `database.py` | 数据库工厂 | ⭐⭐⭐ |
| `llm_factory.py` | LLM工厂 | ⭐⭐⭐ |

**功能说明：**
- **日志工厂**：统一日志管理，支持JSON格式、日志轮转
- **异常工厂**：统一异常处理，错误码体系
- **配置工厂**：YAML配置加载，环境变量覆盖
- **数据库工厂**：SQLAlchemy集成，会话管理
- **LLM工厂**：多模型支持（通义千问、OpenAI）

---

### app/models/ - 数据模型

| 文件 | 说明 | 重要程度 |
|------|------|---------|
| `__init__.py` | 模块导出 | ⭐⭐ |
| `user.py` | 用户模型 | ⭐⭐⭐ |
| `conversation.py` | 对话/消息模型 | ⭐⭐⭐ |
| `document.py` | 文档/反馈模型 | ⭐⭐⭐ |

**数据表：**
- `users` - 用户表
- `conversations` - 对话表
- `messages` - 消息表
- `documents` - 文档表
- `feedbacks` - 反馈表

---

### app/services/ - 业务服务

| 文件 | 说明 | 重要程度 |
|------|------|---------|
| `__init__.py` | 模块导出 | ⭐⭐ |
| `conversation_service.py` | 对话服务 | ⭐⭐⭐ |
| `feedback_service.py` | 反馈服务 | ⭐⭐⭐ |
| `recommendation_service.py` | 推荐服务 | ⭐⭐⭐ |
| `knowledge_base_service.py` | 知识库服务 | ⭐⭐⭐ |

**服务功能：**
- **对话服务**：对话CRUD、消息管理
- **反馈服务**：反馈提交、统计分析
- **推荐服务**：问题推荐、相似问题
- **知识库服务**：文档管理、统计信息

---

### app/api/ - API路由

| 文件 | 说明 | 重要程度 |
|------|------|---------|
| `__init__.py` | 模块导出 | ⭐⭐ |
| `conversation_api.py` | 对话API | ⭐⭐⭐ |
| `feedback_api.py` | 反馈推荐API | ⭐⭐⭐ |
| `knowledge_base_api.py` | 知识库API | ⭐⭐⭐ |

**API端点：**
- `/api/conversations` - 对话管理
- `/api/feedbacks` - 反馈管理
- `/api/recommendations` - 推荐服务
- `/api/knowledge-base` - 知识库管理

---

### app/agents/ - 智能体

| 文件 | 说明 | 重要程度 |
|------|------|---------|
| `__init__.py` | 模块导出 | ⭐⭐ |
| `base_agent.py` | 智能体基类 | ⭐⭐⭐ |
| `coordinator.py` | 智能体协调器 | ⭐⭐⭐ |

**智能体类型：**
- `QAAgent` - 问答智能体
- `DocAnalyzerAgent` - 文档分析智能体
- `RecommenderAgent` - 推荐智能体
- `ReviewerAgent` - 审核智能体

---

### app/workflow/ - 工作流

| 文件 | 说明 | 重要程度 |
|------|------|---------|
| `__init__.py` | 工作流引擎 | ⭐⭐⭐ |

**核心组件：**
- `WorkflowEngine` - 工作流引擎
- `Workflow` - 工作流类
- `BaseNode` - 节点基类
- `ProcessNode` - 处理节点
- `ConditionNode` - 条件节点

---

### app/multimodal/ - 多模态处理

| 文件 | 说明 | 重要程度 |
|------|------|---------|
| `__init__.py` | 模态处理器 | ⭐⭐⭐ |

**处理器类型：**
- `ImageProcessor` - 图片处理器
- `TableProcessor` - 表格处理器
- `ModalityFactory` - 模态工厂

---

### app/middleware/ - 中间件

| 文件 | 说明 | 重要程度 |
|------|------|---------|
| `__init__.py` | 模块导出 | ⭐⭐ |
| `exception_handler.py` | 异常处理中间件 | ⭐⭐⭐ |
| `request_logging.py` | 请求日志中间件 | ⭐⭐⭐ |

---

### app/main.py - 应用入口

| 文件 | 说明 | 重要程度 |
|------|------|---------|
| `main.py` | FastAPI应用入口 | ⭐⭐⭐ |

**功能：**
- 初始化日志、配置、数据库
- 注册中间件和路由
- 管理应用生命周期

---

## retrieval/ - 检索模块

| 文件 | 说明 | 重要程度 |
|------|------|---------|
| `__init__.py` | 模块导出 | ⭐⭐ |
| `pipeline.py` | 检索主流程 | ⭐⭐⭐ |
| `search.py` | 搜索算法 | ⭐⭐⭐ |
| `intent.py` | 意图识别 | ⭐⭐⭐ |
| `query_expansion.py` | 查询扩展 | ⭐⭐⭐ |
| `cache_manager.py` | 缓存管理 | ⭐⭐⭐ |
| `formatting.py` | 结果格式化 | ⭐⭐ |
| `constants.py` | 常量配置 | ⭐⭐ |
| `timing.py` | 耗时统计 | ⭐⭐ |

**检索流程：**
```
问题改写 → 意图识别 → 查询扩展 → 混合检索 → 重排序 → 结果格式化
```

---

## config/ - 配置文件

| 文件 | 说明 | 重要程度 |
|------|------|---------|
| `config.yaml` | 应用配置 | ⭐⭐⭐ |

**配置项：**
- 服务器配置
- LLM配置
- 检索配置
- 缓存配置
- 日志配置

---

## scripts/ - 脚本工具

| 文件 | 说明 | 重要程度 |
|------|------|---------|
| `init_db.py` | 数据库初始化 | ⭐⭐⭐ |

---

## docs/ - 文档目录

| 文件 | 说明 | 重要程度 |
|------|------|---------|
| `API.md` | API接口文档 | ⭐⭐⭐ |
| `ARCHITECTURE.md` | 架构设计文档 | ⭐⭐⭐ |
| `DEPLOYMENT.md` | 部署指南 | ⭐⭐⭐ |
| `DEVELOPMENT.md` | 开发指南 | ⭐⭐⭐ |
| `BEGINNER_GUIDE.md` | 新人学习指南 | ⭐⭐⭐ |
| `REQUIREMENTS.md` | 需求功能文档 | ⭐⭐⭐ |
| `FILE_INDEX.md` | 文件索引（本文档） | ⭐⭐ |

---

## templates/ - 前端模板

| 文件 | 说明 | 重要程度 |
|------|------|---------|
| `index.html` | 聊天主页面 | ⭐⭐⭐ |
| `debug.html` | 调试页面 | ⭐⭐ |

---

## knowledge_base/ - 知识库

| 目录 | 说明 |
|------|------|
| `uploads/` | 用户上传文件 |
| `*.pdf` | PDF文档 |
| `*.docx` | Word文档 |
| `*.txt` | 文本文件 |

---

## vectorstore/ - 向量存储

| 文件 | 说明 |
|------|------|
| `chroma.sqlite3` | ChromaDB数据库 |
| `*.bin` | HNSW索引文件 |

---

## data/ - 数据目录

| 文件 | 说明 |
|------|------|
| `app.db` | SQLite数据库 |

---

## logs/ - 日志目录

| 文件 | 说明 |
|------|------|
| `app.log` | 应用日志 |
| `error.log` | 错误日志 |

---

## 模型目录

### bge-base-zh-v1.5/

| 文件 | 说明 |
|------|------|
| `config.json` | 模型配置 |
| `pytorch_model.bin` | 模型权重 |
| `tokenizer.json` | 分词器 |
| `vocab.txt` | 词表 |

### bge-reranker-base/

| 文件 | 说明 |
|------|------|
| `config.json` | 模型配置 |
| `pytorch_model.bin` | 模型权重 |
| `tokenizer.json` | 分词器 |

---

## 快速查找

### 按功能查找

| 功能 | 主要文件 |
|------|---------|
| 问答接口 | `app/api/conversation_api.py`, `retrieval/pipeline.py` |
| 对话管理 | `app/services/conversation_service.py` |
| 知识库管理 | `app/services/knowledge_base_service.py` |
| 检索算法 | `retrieval/search.py` |
| 意图识别 | `retrieval/intent.py` |
| LLM调用 | `app/core/llm_factory.py` |
| 日志管理 | `app/core/logger.py` |
| 异常处理 | `app/core/exceptions.py` |

### 按修改频率查找

**高频修改：**
- `config/config.yaml` - 配置调整
- `knowledge_base/` - 知识库更新

**中频修改：**
- `app/services/` - 业务逻辑
- `app/api/` - API接口
- `retrieval/` - 检索算法

**低频修改：**
- `app/core/` - 核心组件
- `app/models/` - 数据模型
- `app/middleware/` - 中间件
