# 智能学业问答系统

基于 RAG + 知识图谱 + 多智能体的高校智能问答系统。

---

## ✨ 核心特性

| 特性 | 说明 |
|------|------|
| 🤖 **智能问答** | RAG混合检索，支持多种LLM |
| 📚 **知识库管理** | 自动扫描、批量导入、元数据管理 |
| 🕸️ **知识图谱** | 专业/课程关系、自动构建 |
| 🧠 **多智能体** | Function Calling、路由机制 |
| 👤 **用户画像** | 个性化回答、场景识别 |
| 📊 **评估框架** | RAGAS风格评估 |

---

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置模型

```bash
# 公网配置
cp .env.example .env
# 编辑 .env，填入API Key
```

### 3. 启动服务

```bash
# 任一入口启动的都是同一个应用（同一批路由 + 同一套中间件）
python app.py          # 部署入口（Dockerfile CMD），薄壳，复用 app/ 包
python -m app.main     # 包入口，与之等价（host/port 读同一份 config，默认 127.0.0.1:8089）
```

> `app.py` 与 `app/main.py` 已统一：应用本体只在 `app/` 包内实现，`app.py` 仅 `from app.main import app` 并启动 uvicorn，不再有第二套路由/流式问答实现。

### 4. 访问页面

| 页面 | 地址 |
|------|------|
| 问答页面 | http://localhost:8089/ |
| 调试页面 | http://localhost:8089/debug |
| 知识库管理 | http://localhost:8089/admin/knowledge |
| API文档 | http://localhost:8089/docs |
| 健康检查 | http://localhost:8089/health |
| Prometheus指标 | http://localhost:8089/metrics |

### 5. 自检工具

```bash
# 依赖清单完备性审计（CI 中强制）
python scripts/audit_dependencies.py --fail

# 真实检索健康自检（加载 BGE + Chroma，无需 LLM/网络）
python scripts/smoke_retrieval.py "如何申请缓考"

# 端到端 RAG 流式自检（真实检索 + 完整流式协议校验，无需 LLM API）
python scripts/smoke_rag_flow.py

# 检索质量基准（多问题 top 命中报告；--fail 可在期望未命中时以退出码 1 结束）
python scripts/benchmark_retrieval.py
```

> **上传限制**：`/upload` 单文件默认 **50MB**，可用环境变量 `MAX_UPLOAD_SIZE_MB` 覆盖（支持小数），超限返回 413。
> **溯源去重**：检索结果的来源按「学院+专业+文件+页码」去重，多切块命中同一位置时前端只显示一次。

### 6. 容器部署（可选）

```bash
docker build -t academic-qa .
docker run -p 8089:8089 --env-file .env academic-qa
```

> 容器内以**非 root 用户（appuser）** 运行，降低提权/逃逸面。若以 `-v` 挂载宿主卷到
> `/app/knowledge_base`、`/app/vectorstore` 等可写目录，请确保宿主席位对该卷可写，
> 否则上传/入库会报权限错误。

---

## 📁 项目结构

```
app/
├── core/              # 核心组件（日志、异常、配置、数据库）
├── models/            # 数据模型
├── services/          # 业务服务
├── api/               # API接口
├── agents/            # 智能体
├── tools/             # 工具系统
├── knowledge_graph/   # 知识图谱
├── memory/            # 记忆系统
├── evaluation/        # 评估框架
└── main.py            # 应用入口

rag/                   # RAG 引擎包（检索 / 索引 / 问答封装）
knowledge_base/        # 知识库（直接放文件）
config/                # 配置文件
docs/                  # 文档
tests/                 # 测试
scripts/               # 脚本
```

---

## 🏗️ 架构与问答数据流

### 关键模块职责

| 模块 | 职责 |
|------|------|
| `app.py` | **部署薄壳**（`Dockerfile CMD python app.py`）：仅复用 `app.main.app` 并启动 uvicorn，无独立实现 |
| `app/main.py` | **应用本体**：注册全部页面（`/`、`/debug`、`/admin/knowledge`）、`/api/*` 路由与 `/chat/stream`、安全响应头与 Prometheus `/metrics` |
| `app/api/site_api.py` | 页面入口 + 运维端点（上传/重建/缓存/溯源/Prometheus 指标） |
| `app/core/` | 日志（含敏感信息脱敏 `SensitiveDataFilter`）、配置、数据库、JWT 认证 |
| `rag/retrieval/` | 检索核心：`intent.py`（意图识别→检索聚焦）、`query_expansion.py`（改写/Multi-Query/HyDE）、`search.py`（向量+BM25 混合检索、BM25 与缓存）、`pipeline.py`（检索流水线编排）、`formatting.py`（证据与来源格式化）、`constants.py`（专业/全校事务词表） |
| `rag/` | 索引与问答封装：`indexing.py`（知识库构建入库）、`retrieve.py`（检索门面）、`eval_cache.py`（流式问答）、`source_preview.py`（原文溯源）、`table_extractor.py`（PDF 表格提取）、`cli.py`（RAG 自测脚本） |
| `app/reflection/` | 回答反思、可解释规则评估（无需 LLM）、自动改进 |
| `app/evaluation/` | RAGAS 风格指标（上下文相关/忠实度/答案相关/正确性） |
| `app/agents/` `app/tools/` | 多智能体 Function Calling 与工具注册路由 |
| `app/knowledge_graph/` | 知识图谱自动构建（Neo4j） |
| `app/memory/` | 会话记忆与用户画像 |
| `scripts/` | 依赖审计、检索自检、端到端流式自检、检索质量基准 |

### 一次问答的数据流（`/chat/stream`）

```
用户提问 → 意图识别(classify_intent → 检索聚焦 focus)
        → 查询增强(rephrase / Multi-Query / HyDE；LLM 故障时规则降级，检索不中断)
        → retrieve_documents 混合检索
             ├─ 按专业/全校限定 (extract_major_filter + 事务词表)
             ├─ 向量 top-k 与 BM25 融合，来源去重(学院+专业+文件+页码)
             └─ 5 层检索缓存命中优先(rewrite/intent/multi_query/hyde/hybrid result)
        → 组装证据 + 生成正文(LLM) / 无 LLM 时规则兜底
        → 流式输出四段协议: DEBUG 段 → 结构化来源 JSON → 可读来源 → 正文
        → 经 rag.eval_cache 评估复用缓存
```

> 检索结果数量与缓存命中率经 `/metrics` 暴露（`retrieval_cache_*` 系列），可接入 Prometheus/Grafana。

---

## 🔧 配置说明

### 环境变量（.env）

```bash
# 模型选择
LLM_MODEL=deepseek-chat

# API Key
DEEPSEEK_API_KEY=sk-xxx
# 或
TONGYI_API_KEY=sk-xxx
```

### 配置切换

```bash
# 公网配置
switch.bat public

# 内网配置
switch.bat internal
```

---

## 📚 使用指南

### 知识库管理

**方式1：自动扫描（推荐）**
```bash
# 把文件放到 knowledge_base/ 目录
cp *.pdf knowledge_base/

# 启动服务（自动扫描）
python -m app.main
```

**方式2：前端上传**
- 访问 http://localhost:8089/admin/knowledge
- 支持单文件/批量上传
- 自动识别文档类型

**方式3：批量导入**
```bash
python scripts/batch_import.py
```

### 智能问答

1. 访问 http://localhost:8089
2. 设置用户画像（可选）
3. 输入问题

**示例问题：**
- "人工智能专业毕业学分要求是什么？"
- "计算机和人工智能专业有什么区别？"
- "推荐一些选修课"

---

## 🎯 功能详解

### RAG检索

- 混合检索：向量 + BM25
- 重排序：BGE Reranker
- 查询扩展：Multi-Query、HyDE
- 上下文压缩

### 知识图谱

- Neo4j支持
- 实体关系管理
- 专业对比、课程推荐
- 自动构建（GraphRAG）

### 多智能体

- Function Calling
- 智能路由（简单/复杂问题）
- 工具系统（10+内置工具）

### 评估框架

- RAGAS风格评估
- 4个评估指标
- 批量评估支持

---

## 📖 文档

| 文档 | 说明 |
|------|------|
| [API接口文档](docs/API接口文档.md) | API接口说明 |
| [系统架构文档](docs/系统架构文档.md) | 架构设计 |
| [部署指南](docs/部署指南.md) | 部署教程 |
| [开发指南](docs/开发指南.md) | 开发规范 |
| [功能使用指南](docs/功能使用指南.md) | 功能详解 |
| [项目亮点](docs/项目亮点（面试专用）.md) | 面试参考 |

---

## 🛠️ 技术栈

| 类别 | 技术 |
|------|------|
| Web框架 | FastAPI |
| LLM | DeepSeek、通义千问、OpenAI、Ollama |
| 向量库 | ChromaDB |
| 知识图谱 | Neo4j |
| 数据库 | SQLite |
| 缓存 | Redis（可选） |
| 认证 | JWT |
| 前端 | Tailwind CSS |

---

## 📊 项目数据

| 指标 | 数值 |
|------|------|
| Python文件 | 80+ |
| 代码行数 | 20,000+ |
| API接口 | 50+ |
| 文档 | 15+ |

---

## 🤝 贡献

欢迎提交Issue和Pull Request！

---

## 📄 许可证

MIT License

---

## 🔗 链接

- GitHub: https://github.com/you5948888-dev/IntelligentAcademicQA
