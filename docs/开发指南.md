# 智能学业问答系统 - 开发文档

## 概述

本文档面向开发者，介绍如何参与智能学业问答系统的开发。

## 开发环境搭建

### 1. 克隆仓库

```bash
git clone https://github.com/you5948888-dev/IntelligentAcademicQA.git
cd IntelligentAcademicQA
```

### 2. 创建开发环境

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
pip install -r requirements.txt
```

### 3. 配置开发环境

```bash
cp .env.example .env
# 编辑.env文件，填入API Key
```

### 4. 初始化数据库

```bash
python scripts/init_db.py
```

### 5. 启动开发服务器

```bash
python app/main.py
```

## 项目结构

```
rag_0319/
├── app/                              # 主应用包
│   ├── core/                         # 核心模块
│   ├── models/                       # 数据模型
│   ├── services/                     # 业务服务
│   ├── api/                          # API路由
│   ├── agents/                       # 智能体
│   ├── workflow/                     # 工作流
│   ├── multimodal/                   # 多模态处理
│   ├── middleware/                    # 中间件
│   └── main.py                       # 应用入口
├── retrieval/                        # 检索模块
├── config/                           # 配置文件
├── scripts/                          # 脚本
├── docs/                             # 文档
├── tests/                            # 测试
├── templates/                        # 前端模板
├── knowledge_base/                   # 知识库
├── vectorstore/                      # 向量库
├── data/                             # 数据目录
└── logs/                             # 日志目录
```

## 核心模块开发

### 1. 添加新的LLM支持

#### 步骤

1. 在 `app/core/llm_factory.py` 中添加新的LLM类：

```python
class NewLLM(BaseLLM):
    """新LLM适配器。"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._init_client()
    
    def _init_client(self):
        # 初始化客户端
        pass
    
    def invoke(self, prompt: str, **kwargs) -> str:
        # 实现同步调用
        pass
    
    async def ainvoke(self, prompt: str, **kwargs) -> str:
        # 实现异步调用
        pass
    
    async def stream(self, prompt: str, **kwargs) -> AsyncIterator[str]:
        # 实现流式调用
        pass
```

2. 在 `LLMProvider` 枚举中添加新提供商：

```python
class LLMProvider(str, Enum):
    TONGYI = "tongyi"
    OPENAI = "openai"
    NEW_LLM = "new_llm"  # 新增
```

3. 在 `LLMFactory._create_llm` 中添加创建逻辑：

```python
@classmethod
def _create_llm(cls, provider: str, config: Dict[str, Any]) -> BaseLLM:
    if provider == LLMProvider.NEW_LLM:
        return NewLLM(config)
    # ...
```

### 2. 添加新的智能体

#### 步骤

1. 在 `app/agents/base_agent.py` 中添加新的智能体类：

```python
class NewAgent(BaseAgent):
    """新智能体。"""
    
    def __init__(self):
        super().__init__("NewAgent", AgentRole.NEW_ROLE)
    
    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        # 实现处理逻辑
        pass
```

2. 在 `AgentRole` 枚举中添加新角色：

```python
class AgentRole(str, Enum):
    QA = "qa"
    DOC_ANALYZER = "doc_analyzer"
    RECOMMENDER = "recommender"
    REVIEWER = "reviewer"
    NEW_ROLE = "new_role"  # 新增
```

3. 在 `AgentCoordinator.initialize` 中注册新智能体：

```python
@classmethod
def initialize(cls) -> None:
    # ...
    cls.register_agent(NewAgent())
```

### 3. 添加新的API路由

#### 步骤

1. 在 `app/api/` 目录下创建新的路由文件：

```python
# app/api/new_api.py
from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/api/new", tags=["新功能"])

@router.get("/endpoint")
async def new_endpoint():
    # 实现逻辑
    return {"status": "success"}
```

2. 在 `app/main.py` 中注册路由：

```python
from .api.new_api import router as new_router

app.include_router(new_router)
```

### 4. 添加新的数据模型

#### 步骤

1. 在 `app/models/` 目录下创建新的模型文件：

```python
# app/models/new_model.py
from sqlalchemy import Column, Integer, String
from ..core.database import Base

class NewModel(Base):
    __tablename__ = "new_table"
    
    id = Column(Integer, primary_key=True)
    name = Column(String(100))
```

2. 在 `app/models/__init__.py` 中导出：

```python
from .new_model import NewModel
```

3. 在 `scripts/init_db.py` 中导入模型：

```python
from app.models import NewModel
```

## 测试

### 运行测试

```bash
# 运行所有测试
pytest

# 运行特定测试
pytest tests/test_api.py

# 运行带覆盖率的测试
pytest --cov=app tests/
```

### 编写测试

```python
# tests/test_api.py
import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_create_conversation():
    response = client.post("/api/conversations", json={"title": "测试"})
    assert response.status_code == 200
    assert response.json()["status"] == "success"
```

## 代码规范

### 1. 命名规范

- **类名**: PascalCase (如 `UserService`)
- **函数名**: snake_case (如 `get_user`)
- **变量名**: snake_case (如 `user_id`)
- **常量**: UPPER_SNAKE_CASE (如 `MAX_RETRY`)

### 2. 文档字符串

```python
def function_name(param1: str, param2: int) -> dict:
    """函数简短描述。
    
    详细描述（如果需要）。
    
    Args:
        param1: 参数1描述
        param2: 参数2描述
    
    Returns:
        返回值描述
    
    Raises:
        ExceptionType: 异常描述
    """
    pass
```

### 3. 类型注解

```python
from typing import Optional, List, Dict, Any

def process_data(
    data: List[Dict[str, Any]],
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    pass
```

### 4. 错误处理

```python
from app.core import ExceptionFactory, ErrorCode

def risky_operation():
    try:
        # 可能出错的操作
        pass
    except ValueError as e:
        raise ExceptionFactory.validation(str(e))
    except Exception as e:
        raise ExceptionFactory.wrap_exception(e)
```

### 5. 日志使用

```python
from app.core import get_logger

logger = get_logger(__name__)

def my_function():
    logger.info("开始处理")
    try:
        # 逻辑
        logger.info("处理完成")
    except Exception as e:
        logger.error(f"处理失败: {e}", exc_info=True)
        raise
```

## Git工作流

### 1. 分支策略

- `main`: 生产分支
- `develop`: 开发分支
- `feature/*`: 功能分支
- `bugfix/*`: 修复分支
- `release/*`: 发布分支

### 2. 提交规范

```
<type>(<scope>): <subject>

<body>

<footer>
```

**类型:**
- `feat`: 新功能
- `fix`: 修复
- `docs`: 文档
- `style`: 格式
- `refactor`: 重构
- `test`: 测试
- `chore`: 构建/工具

**示例:**
```
feat(api): 添加对话管理API

- 创建对话
- 获取对话列表
- 删除对话

Closes #123
```

### 3. 版本号

使用语义化版本：`主版本.次版本.修订版本`

- 主版本: 不兼容的API变更
- 次版本: 向后兼容的功能性新增
- 修订版本: 向后兼容的问题修正

## 发布流程

### 1. 准备发布

```bash
# 更新版本号
# 更新CHANGELOG.md
# 运行测试
pytest

# 提交
git add .
git commit -m "release: v1.0.0"
git tag v1.0.0
```

### 2. 发布到GitHub

```bash
git push origin main --tags
```

### 3. 创建Release

在GitHub上创建新的Release，附带发布说明。

## 常见问题

### Q: 如何添加新的检索策略？

A: 在 `retrieval/search.py` 中添加新的搜索函数，然后在 `pipeline.py` 中集成。

### Q: 如何添加新的文档类型支持？

A: 在 `indexing.py` 中添加新的文档加载器。

### Q: 如何优化检索效果？

A: 
1. 调整 `config.yaml` 中的检索参数
2. 优化查询改写逻辑
3. 调整重排序权重

### Q: 如何添加用户认证？

A: 
1. 添加用户模型
2. 实现认证中间件
3. 在API路由中添加权限检查

## 联系方式

- GitHub Issues: https://github.com/you5948888-dev/IntelligentAcademicQA/issues
- 邮箱: [待添加]
