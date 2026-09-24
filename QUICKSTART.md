# AgentFlow 快速参考

## 启动项目

```bash
# 方式1：直接启动
python -m app.main

# 方式2：使用启动脚本
start.bat

# 方式3：初始化演示数据后启动
python scripts/init_demo.py
python -m app.main
```

## 访问地址

| 页面 | 地址 |
|------|------|
| 问答页面 | http://localhost:8089 |
| 知识库管理 | http://localhost:8089/admin/knowledge |
| API文档 | http://localhost:8089/docs |

## 配置模型

```bash
# 编辑 .env 文件
LLM_MODEL=deepseek-chat
DEEPSEEK_API_KEY=sk-你的key
```

## 知识库管理

```bash
# 方式1：自动扫描（推荐）
# 把文件放到 knowledge_base/ 目录，启动服务自动扫描

# 方式2：前端上传
# 访问 http://localhost:8089/admin/knowledge

# 方式3：批量导入
python scripts/batch_import.py
```

## 运行测试

```bash
python -m pytest tests/ -v
```

## 项目结构

```
app/
├── core/           # 核心组件
├── models/         # 数据模型
├── services/       # 业务服务
├── api/            # API接口
├── agents/         # 智能体
├── tools/          # 工具系统
├── knowledge_graph/# 知识图谱
├── memory/         # 记忆系统
└── main.py         # 应用入口
```
