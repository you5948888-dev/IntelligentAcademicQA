# 新人学习指南

欢迎加入智能学业问答系统项目！本指南将帮助你快速了解和上手项目。

## 一、项目简介

### 1.1 项目是什么？

智能学业问答系统是一个基于**RAG（检索增强生成）**技术的高校智能问答系统。简单来说：

- **用户提问** → 系统从知识库中检索相关文档 → 用大模型生成回答
- 类似于"智能版的文档搜索引擎"

### 1.2 核心价值

- 📚 帮助学生快速获取学业相关信息（学分要求、培养方案、奖学金政策等）
- 🔍 支持多专业、多文档类型的知识检索
- 💬 支持多轮对话、上下文理解

### 1.3 技术栈概览

| 组件 | 技术 | 作用 |
|------|------|------|
| Web框架 | FastAPI | 提供API服务 |
| 大语言模型 | 通义千问/OpenAI | 生成回答 |
| 向量数据库 | ChromaDB | 存储文档向量 |
| 关系数据库 | SQLite | 存储用户、对话等 |
| 前端 | HTML/CSS/JS | 用户界面 |

---

## 二、环境搭建

### 2.1 前置要求

- Python 3.10+
- Git
- 8GB+ 内存

### 2.2 搭建步骤

```bash
# 1. 克隆项目
git clone https://github.com/you5948888-dev/IntelligentAcademicQA.git
cd IntelligentAcademicQA

# 2. 创建虚拟环境
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

# 3. 安装依赖
pip install -r requirements.txt

# 4. 配置环境变量
cp .env.example .env
# 编辑 .env 文件，填入你的API Key

# 5. 初始化数据库
python scripts/init_db.py

# 6. 启动服务
python app/main.py
```

### 2.3 获取API Key

1. 访问 [阿里云DashScope](https://dashscope.console.aliyun.com/apiKey)
2. 注册/登录账号
3. 创建API Key
4. 复制到 `.env` 文件中

---

## 三、项目结构速览

```
rag_0319/
├── app/                    # 🏠 主应用代码
│   ├── core/               # ⚙️ 核心组件（日志、异常、配置、数据库、LLM）
│   ├── models/             # 📦 数据模型（用户、对话、文档）
│   ├── services/           # 🔧 业务逻辑（对话、反馈、推荐）
│   ├── api/                # 🌐 API接口
│   ├── agents/             # 🤖 智能体
│   ├── workflow/           # 📊 工作流
│   ├── multimodal/         # 🖼️ 多模态处理
│   ├── middleware/          # 🔌 中间件
│   └── main.py             # 🚀 应用入口
├── retrieval/              # 🔍 检索模块（核心RAG逻辑）
├── config/                 # ⚙️ 配置文件
├── docs/                   # 📚 文档
├── scripts/                # 📜 脚本工具
├── templates/              # 🎨 前端页面
├── knowledge_base/         # 📁 知识库文档
├── vectorstore/            # 💾 向量存储
├── data/                   # 💿 数据库文件
└── logs/                   # 📝 日志文件
```

---

## 四、核心概念

### 4.1 什么是RAG？

```
RAG = Retrieval（检索） + Augmented（增强） + Generation（生成）
```

**工作流程：**

1. **用户提问**："人工智能专业毕业学分要求是什么？"
2. **检索**：从知识库中找到相关文档片段
3. **增强**：将文档片段作为上下文
4. **生成**：大模型基于上下文生成回答

### 4.2 什么是向量检索？

- 将文档转换为数字向量（嵌入）
- 通过计算向量相似度来查找相关文档
- 比关键词搜索更智能，能理解语义

### 4.3 什么是混合检索？

同时使用两种检索方式：
- **向量检索**：理解语义相似性
- **BM25检索**：精确关键词匹配
- 两者结合，效果更好

---

## 五、常见任务

### 5.1 添加新的知识文档

1. 将文档放入 `knowledge_base/` 目录
2. 支持格式：PDF、Word、TXT、Markdown
3. 重建索引：
   ```bash
   python indexing.py
   ```

### 5.2 修改系统配置

编辑 `config/config.yaml`：

```yaml
llm:
  model: "qwen-turbo"  # 修改模型
  temperature: 0.3      # 调整创造性

retrieval:
  top_k: 6             # 返回文档数量
```

### 5.3 查看日志

```bash
# 实时日志
tail -f logs/app.log

# 错误日志
tail -f logs/error.log
```

### 5.4 测试API

```bash
# 测试问答接口
curl -X POST http://localhost:8089/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "人工智能专业毕业学分要求是什么？"}'
```

---

## 六、开发流程

### 6.1 Git工作流

```bash
# 1. 创建功能分支
git checkout -b feature/my-feature

# 2. 开发代码
# ...

# 3. 提交代码
git add .
git commit -m "feat: 添加新功能"

# 4. 推送分支
git push origin feature/my-feature

# 5. 创建Pull Request
```

### 6.2 提交规范

```
<类型>(<范围>): <描述>

类型：
- feat: 新功能
- fix: 修复bug
- docs: 文档更新
- style: 代码格式
- refactor: 重构
- test: 测试
- chore: 构建/工具
```

### 6.3 代码规范

- 使用类型注解
- 编写文档字符串
- 遵循PEP 8规范
- 使用日志而非print

---

## 七、常见问题

### Q1: 启动报错"API Key未配置"

**解决方案：**
1. 检查 `.env` 文件是否存在
2. 检查 `TONGYI_API_KEY` 是否正确填写
3. 确保没有多余的空格或引号

### Q2: 模型加载失败

**解决方案：**
1. 检查模型目录是否存在
2. 检查模型文件是否完整
3. 检查磁盘空间是否充足

### Q3: 检索结果不准确

**解决方案：**
1. 检查知识库文档是否已索引
2. 调整 `config.yaml` 中的检索参数
3. 尝试不同的检索策略

### Q4: 内存不足

**解决方案：**
1. 减少 `top_k` 参数
2. 减小 `chunk_size` 参数
3. 增加系统内存

---

## 八、学习资源

### 8.1 相关技术学习

- [FastAPI官方文档](https://fastapi.tiangolo.com/)
- [LangChain官方文档](https://python.langchain.com/)
- [ChromaDB官方文档](https://docs.trychroma.com/)
- [RAG技术介绍](https://www.pinecone.io/learn/retrieval-augmented-generation/)

### 8.2 项目文档

- `docs/API.md` - API接口文档
- `docs/ARCHITECTURE.md` - 架构设计文档
- `docs/DEPLOYMENT.md` - 部署指南
- `docs/DEVELOPMENT.md` - 开发指南

---

## 九、联系方式

- **GitHub Issues**: [提交问题](https://github.com/you5948888-dev/IntelligentAcademicQA/issues)
- **代码仓库**: [GitHub](https://github.com/you5948888-dev/IntelligentAcademicQA)

---

## 十、下一步

1. ✅ 完成环境搭建
2. ✅ 运行项目，体验功能
3. ✅ 阅读架构文档，理解系统设计
4. ✅ 选择一个小功能开始开发
5. ✅ 提交你的第一个PR！

**祝你学习愉快！🎉**
