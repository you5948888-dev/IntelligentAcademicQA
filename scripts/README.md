# 脚本工具说明

## 脚本列表

| 脚本 | 功能 | 使用方法 |
|------|------|---------|
| `init_demo.py` | 初始化演示数据 | `python scripts/init_demo.py` |
| `batch_import.py` | 批量导入文档 | `python scripts/batch_import.py` |
| `health_check.py` | 系统健康检查 | `python scripts/health_check.py` |
| `validate_config.py` | 配置验证 | `python scripts/validate_config.py` |
| `quick_test.py` | 快速测试 | `python scripts/quick_test.py` |
| `api_examples.py` | API使用示例 | `python scripts/api_examples.py` |

## 使用流程

```bash
# 1. 验证配置
python scripts/validate_config.py

# 2. 初始化演示数据
python scripts/init_demo.py

# 3. 快速测试
python scripts/quick_test.py

# 4. 启动服务
python -m app.main
```
