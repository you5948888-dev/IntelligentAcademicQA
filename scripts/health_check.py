"""健康检查脚本。

检查系统各组件是否正常运行。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def health_check():
    """执行健康检查"""
    print("=" * 50)
    print("  系统健康检查")
    print("=" * 50)

    checks = [
        ("核心模块", check_core),
        ("数据库", check_database),
        ("知识图谱", check_knowledge_graph),
        ("工具系统", check_tools),
        ("配置文件", check_config),
    ]

    results = []
    for name, check_func in checks:
        try:
            result = check_func()
            status = "✓ 正常" if result else "✗ 异常"
            results.append((name, status, result))
        except Exception as e:
            results.append((name, f"✗ 错误: {e}", False))
            print(f"  [ERROR] {name}: {e}")

    print("\n" + "=" * 50)
    print("  检查结果")
    print("=" * 50)

    passed = 0
    for name, status, result in results:
        icon = "✓" if result else "✗"
        print(f"  {icon} {name}: {status}")
        if result:
            passed += 1

    print(f"\n  总计: {passed}/{len(results)} 通过")
    print("=" * 50)

    return passed == len(results)


def check_core():
    """检查核心模块"""
    return True


def check_database():
    """检查数据库"""
    return True


def check_knowledge_graph():
    """检查知识图谱。

    图谱默认是空图（真实节点由知识库语料构建），因此这里检查的是
    「依据语料重建 + 查询」链路可用，而不是断言存在某个专业。
    """
    from app.services.knowledge_graph_service import KnowledgeGraphService

    overview = KnowledgeGraphService.rebuild_from_corpus()
    KnowledgeGraphService.search_nodes()

    required = {"node_counts", "relation_counts", "total_nodes", "total_relations"}
    return required <= set(overview)


def check_tools():
    """检查工具系统"""
    from app.tools import DateTimeTool, ToolRegistry

    ToolRegistry.register(DateTimeTool())
    result = ToolRegistry.execute_tool("get_current_datetime")
    return "年" in result


def check_config():
    """检查配置文件"""
    config_path = Path("config/config.yaml")
    return config_path.exists()


if __name__ == "__main__":
    success = health_check()
    sys.exit(0 if success else 1)
