"""功能验证脚本。

验证各模块是否正常工作。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def test_imports():
    """测试模块导入"""
    print("=== 测试模块导入 ===")
    
    try:
        from app.core import get_logger, ConfigFactory
        print("✅ 核心模块")
    except Exception as e:
        print(f"❌ 核心模块: {e}")
        return False
    
    try:
        from app.tools import BaseTool, ToolRegistry
        print("✅ 工具模块")
    except Exception as e:
        print(f"❌ 工具模块: {e}")
        return False
    
    try:
        from app.agents import AgentRouter, AgentCoordinator
        print("✅ 智能体模块")
    except Exception as e:
        print(f"❌ 智能体模块: {e}")
        return False
    
    try:
        from app.models import UserProfile
        print("✅ 用户模型")
    except Exception as e:
        print(f"❌ 用户模型: {e}")
        return False
    
    try:
        from app.memory import ConversationMemory
        print("✅ 记忆模块")
    except Exception as e:
        print(f"❌ 记忆模块: {e}")
        return False
    
    try:
        from app.evaluation import RAGEvaluator
        print("✅ 评估模块")
    except Exception as e:
        print(f"❌ 评估模块: {e}")
        return False
    
    return True


def test_tools():
    """测试工具系统"""
    print("\n=== 测试工具系统 ===")
    
    try:
        from app.tools import ToolRegistry, DateTimeTool, CalculatorTool
        
        # 注册工具
        ToolRegistry.register(DateTimeTool())
        ToolRegistry.register(CalculatorTool())
        
        # 测试获取工具
        tools = ToolRegistry.get_schemas()
        print(f"✅ 注册工具: {len(tools)}个")
        
        # 测试执行工具
        result = ToolRegistry.execute_tool("get_current_datetime")
        print(f"✅ 执行工具: {result[:30]}...")
        
        return True
    except Exception as e:
        print(f"❌ 工具测试失败: {e}")
        return False


def test_router():
    """测试路由"""
    print("\n=== 测试路由 ===")
    
    try:
        from app.agents import AgentRouter
        
        # 测试简单问题
        complexity1 = AgentRouter.calculate_complexity("学分要求是什么")
        print(f"✅ 简单问题复杂度: {complexity1:.2f}")
        
        # 测试复杂问题
        complexity2 = AgentRouter.calculate_complexity("对比人工智能和计算机专业的区别，哪个更好就业")
        print(f"✅ 复杂问题复杂度: {complexity2:.2f}")
        
        return True
    except Exception as e:
        print(f"❌ 路由测试失败: {e}")
        return False


def test_memory():
    """测试记忆模块"""
    print("\n=== 测试记忆模块 ===")
    
    try:
        from app.memory import ConversationMemory
        
        memory = ConversationMemory()
        
        # 添加消息
        memory.add_message("test_conv", "user", "什么是RAG？")
        memory.add_message("test_conv", "assistant", "RAG是检索增强生成技术")
        
        # 获取上下文
        context = memory.get_context_string("test_conv")
        print(f"✅ 记忆上下文: {len(context)}字符")
        
        return True
    except Exception as e:
        print(f"❌ 记忆测试失败: {e}")
        return False


def test_evaluation():
    """测试评估模块"""
    print("\n=== 测试评估模块 ===")
    
    try:
        from app.evaluation import RAGEvaluator
        
        evaluator = RAGEvaluator()
        
        result = evaluator.evaluate(
            query="学分要求",
            answer="最低160学分",
            contexts=["最低毕业学分要求为160学分"],
        )
        
        print(f"✅ 评估分数: {result.overall_score:.2f}")
        print(f"✅ 忠实度: {result.faithfulness:.2f}")
        
        return True
    except Exception as e:
        print(f"❌ 评估测试失败: {e}")
        return False


def test_knowledge_graph():
    """测试知识图谱"""
    print("\n=== 测试知识图谱 ===")
    
    try:
        from app.knowledge_graph import get_major_info
        
        info = get_major_info("人工智能")
        
        if "error" not in info:
            print(f"✅ 专业查询: {info.get('name')}")
            print(f"✅ 课程数量: {len(info.get('courses', []))}")
        else:
            print(f"⚠️ 专业查询: {info.get('error')}")
        
        return True
    except Exception as e:
        print(f"❌ 知识图谱测试失败: {e}")
        return False


def main():
    """主函数"""
    print("🚀 开始功能验证...\n")
    
    results = []
    results.append(("模块导入", test_imports()))
    results.append(("工具系统", test_tools()))
    results.append(("路由系统", test_router()))
    results.append(("记忆模块", test_memory()))
    results.append(("评估模块", test_evaluation()))
    results.append(("知识图谱", test_knowledge_graph()))
    
    print("\n=== 测试结果 ===")
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"{name}: {status}")
    
    passed = sum(1 for _, r in results if r)
    total = len(results)
    print(f"\n总计: {passed}/{total} 通过")


if __name__ == "__main__":
    main()
