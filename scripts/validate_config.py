"""配置验证脚本。

验证配置是否正确。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def validate_config():
    """验证配置"""
    print("=" * 50)
    print("  配置验证")
    print("=" * 50)
    
    checks = [
        ("配置文件", check_config_file),
        ("环境变量", check_env_file),
        ("数据库配置", check_database_config),
        ("LLM配置", check_llm_config),
        ("目录结构", check_directories),
    ]
    
    results = []
    for name, check_func in checks:
        try:
            result, message = check_func()
            results.append((name, result, message))
        except Exception as e:
            results.append((name, False, str(e)))
    
    print("\n" + "=" * 50)
    print("  验证结果")
    print("=" * 50)
    
    passed = 0
    for name, result, message in results:
        icon = "✓" if result else "✗"
        print(f"  {icon} {name}: {message}")
        if result:
            passed += 1
    
    print(f"\n  总计: {passed}/{len(results)} 通过")
    print("=" * 50)
    
    if passed < len(results):
        print("\n建议：")
        print("1. 确保 .env 文件存在并配置正确")
        print("2. 确保 config/config.yaml 存在")
        print("3. 运行 python scripts/init_demo.py 初始化")


def check_config_file():
    """检查配置文件"""
    config_path = Path("config/config.yaml")
    if config_path.exists():
        return True, "存在"
    return False, "不存在"


def check_env_file():
    """检查环境变量文件"""
    env_path = Path(".env")
    if env_path.exists():
        return True, "存在"
    return False, "不存在（请复制 .env.example 为 .env）"


def check_database_config():
    """检查数据库配置"""
    db_path = Path("data")
    if db_path.exists():
        return True, "目录存在"
    return False, "目录不存在（启动时自动创建）"


def check_llm_config():
    """检查LLM配置"""
    env_path = Path(".env")
    if not env_path.exists():
        return False, ".env 文件不存在"
    
    content = env_path.read_text()
    if "LLM_MODEL" in content:
        return True, "已配置"
    return False, "未配置 LLM_MODEL"


def check_directories():
    """检查目录结构"""
    required = ["app", "config", "knowledge_base", "templates"]
    missing = [d for d in required if not Path(d).exists()]
    
    if not missing:
        return True, "目录结构完整"
    return False, f"缺少目录: {', '.join(missing)}"


if __name__ == "__main__":
    validate_config()
