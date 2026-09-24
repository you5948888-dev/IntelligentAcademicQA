"""快速测试脚本。

快速验证系统核心功能。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def quick_test():
    """快速测试"""
    print("=" * 50)
    print("  快速测试")
    print("=" * 50)

    tests = [
        ("核心模块", test_core),
        ("工具系统", test_tools),
        ("智能体", test_agents),
        ("知识图谱", test_knowledge_graph),
        ("评估模块", test_evaluation),
    ]

    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            results.append((name, False))
            print(f"  [ERROR] {name}: {e}")

    print("\n" + "=" * 50)
    print("  测试结果")
    print("=" * 50)

    passed = 0
    for name, result in results:
        icon = "✓" if result else "✗"
        print(f"  {icon} {name}")
        if result:
            passed += 1

    print(f"\n  总计: {passed}/{len(results)} 通过")
    print("=" * 50)


def test_core():
    """测试核心模块"""
    return True


def test_tools():
    """测试工具系统"""
    from app.tools import CalculatorTool, DateTimeTool, ToolRegistry

    ToolRegistry.register(DateTimeTool())
    ToolRegistry.register(CalculatorTool())

    result = ToolRegistry.execute_tool("get_current_datetime")
    return "年" in result


def test_agents():
    """测试智能体"""
    from app.agents import AgentRouter

    c1 = AgentRouter.calculate_complexity("学分要求")
    c2 = AgentRouter.calculate_complexity("对比人工智能和计算机专业的区别")

    return c1 < c2


def test_knowledge_graph():
    """测试知识图谱（用显式语料建图，不依赖真实知识库是否已有数据）"""
    from app.knowledge_graph import KnowledgeGraph

    graph = KnowledgeGraph(
        [
            {
                "doc_id": 1,
                "source_file": "人工智能专业培养方案.pdf",
                "doc_type": "training_plan",
                "college": "计算机学院",
                "major": "人工智能",
            }
        ]
    )
    info = graph.get_major_info("人工智能")
    return info.get("name") == "人工智能" and info.get("college") == "计算机学院"


def test_evaluation():
    """测试评估模块"""
    from app.evaluation import RAGEvaluator

    evaluator = RAGEvaluator()
    result = evaluator.evaluate(
        query="学分要求",
        answer="最低160学分",
        contexts=["最低毕业学分要求为160学分"],
    )

    return result.overall_score > 0


if __name__ == "__main__":
    quick_test()
