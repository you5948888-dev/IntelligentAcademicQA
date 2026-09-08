"""演示数据初始化脚本。

一键初始化演示环境：
- 创建示例知识库
- 初始化知识图谱
- 创建示例用户
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def init_demo_data():
    """初始化演示数据"""
    print("=" * 50)
    print("初始化演示数据")
    print("=" * 50)

    # 1. 初始化数据库
    print("\n[1/4] 初始化数据库...")
    init_database()

    # 2. 初始化知识图谱
    print("\n[2/4] 初始化知识图谱...")
    init_knowledge_graph()

    # 3. 创建示例知识库文件
    print("\n[3/4] 创建示例知识库...")
    create_sample_knowledge_base()

    # 4. 扫描知识库
    print("\n[4/4] 扫描知识库...")
    scan_knowledge_base()

    print("\n" + "=" * 50)
    print("演示数据初始化完成！")
    print("=" * 50)
    print("\n启动服务：python app/main.py")
    print("访问：http://localhost:8089")


def init_database():
    """初始化数据库"""
    try:
        from app.core import ConfigFactory, DatabaseFactory

        config = ConfigFactory.load("config/config.yaml")
        database_url = config.get("database.url", "sqlite:///data/app.db")

        DatabaseFactory.initialize(database_url)
        DatabaseFactory.create_tables()

        print("  ✓ 数据库初始化完成")
    except Exception as e:
        print(f"  ✗ 数据库初始化失败: {e}")


def init_knowledge_graph():
    """初始化知识图谱"""
    try:
        from app.knowledge_graph.neo4j_manager import Neo4jManager, init_neo4j_with_sample_data

        manager = Neo4jManager()
        manager.connect()
        init_neo4j_with_sample_data()

        print("  ✓ 知识图谱初始化完成")
    except Exception as e:
        print(f"  ⚠ 知识图谱初始化跳过: {e}")


def create_sample_knowledge_base():
    """创建示例知识库"""
    try:
        kb_dir = Path("knowledge_base")
        kb_dir.mkdir(exist_ok=True)

        # 创建示例文件
        samples = [
            (
                "培养方案_人工智能专业.md",
                """# 人工智能专业培养方案

## 一、培养目标
本专业培养具有扎实的计算机科学和人工智能基础...

## 二、学制与学分
- 学制：4年
- 最低毕业学分：160学分

## 三、主要课程
1. 数据结构（4学分）
2. 机器学习（3学分）
3. 深度学习（3学分）
4. 计算机视觉（3学分）
5. 自然语言处理（3学分）
""",
            ),
            (
                "学生手册_本科生.md",
                """# 本科生学生手册

## 一、入学与注册
...

## 二、课程学习
- 选课要求
- 成绩管理

## 三、毕业要求
- 完成规定学分
- 通过毕业设计
""",
            ),
            (
                "奖学金政策.md",
                """# 奖学金政策

## 一、国家奖学金
- 金额：8000元/年
- 条件：成绩优异

## 二、校级奖学金
- 一等奖：5000元/年
- 二等奖：3000元/年
- 三等奖：1000元/年
""",
            ),
        ]

        for filename, content in samples:
            filepath = kb_dir / filename
            if not filepath.exists():
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(content)

        print(f"  ✓ 示例知识库创建完成 ({len(samples)} 个文件)")
    except Exception as e:
        print(f"  ✗ 示例知识库创建失败: {e}")


def scan_knowledge_base():
    """扫描知识库"""
    try:
        from app.services.scanner_service import scan_knowledge_base

        result = scan_knowledge_base()
        print(f"  ✓ 知识库扫描完成: {result}")
    except Exception as e:
        print(f"  ⚠ 知识库扫描跳过: {e}")


if __name__ == "__main__":
    init_demo_data()
