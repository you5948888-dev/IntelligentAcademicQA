# 贡献指南

感谢您对智能学业问答系统的关注！本文档将帮助您参与项目开发。

---

## 开发环境

### 1. 克隆项目

```bash
git clone https://github.com/you5948888-dev/IntelligentAcademicQA.git
cd IntelligentAcademicQA
```

### 2. 创建虚拟环境

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 填入API Key
```

---

## 代码规范

### 命名规范

- **类名**：PascalCase（如 `UserService`）
- **函数名**：snake_case（如 `get_user`）
- **变量名**：snake_case（如 `user_id`）
- **常量**：UPPER_SNAKE_CASE（如 `MAX_RETRY`）

### 文档字符串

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

### 类型注解

```python
from typing import Optional, List, Dict, Any

def process_data(
    data: List[Dict[str, Any]],
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    pass
```

---

## Git工作流

### 分支策略

- `main`: 生产分支
- `develop`: 开发分支
- `feature/*`: 功能分支
- `bugfix/*`: 修复分支

### 提交规范

```
<type>(<scope>): <subject>

类型：
- feat: 新功能
- fix: 修复
- docs: 文档
- style: 格式
- refactor: 重构
- test: 测试
- chore: 构建/工具
```

**示例：**
```
feat(api): 添加对话管理API

- 创建对话
- 获取对话列表
- 删除对话
```

---

## 测试

### 运行测试

```bash
# 运行所有测试
pytest

# 运行特定测试
pytest tests/test_evaluation.py

# 运行带覆盖率的测试
pytest --cov=app tests/
```

### 编写测试

```python
import pytest
from app.core import ExceptionFactory

class TestMyFeature:
    def setup_method(self):
        """测试前准备。"""
        pass
    
    def test_success_case(self):
        """测试成功情况。"""
        result = my_function("input")
        assert result == "expected"
    
    def test_error_case(self):
        """测试异常情况。"""
        with pytest.raises(ExceptionFactory.validation):
            my_function("invalid")
```

---

## 提交Pull Request

1. Fork项目
2. 创建功能分支
3. 编写代码和测试
4. 确保测试通过
5. 提交PR并描述变更

---

## 问题反馈

- GitHub Issues: [提交问题](https://github.com/you5948888-dev/IntelligentAcademicQA/issues)

---

## 许可证

本项目采用 MIT 许可证。
