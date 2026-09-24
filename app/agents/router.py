"""智能体路由器。

根据问题复杂度决定是否使用多智能体：
- 简单问题：直接RAG（快速响应）
- 复杂问题：多智能体流程（高质量）
"""

from typing import Any, Dict, List

from ..core import get_config, get_logger

logger = get_logger(__name__)


class AgentRouter:
    """智能体路由器。

    使用示例：
        # 判断是否使用多智能体
        if AgentRouter.should_use_agents(query):
            result = coordinator.process_complex(query, context)
        else:
            result = coordinator.process_simple(query, context)
    """

    # 复杂问题关键词
    COMPLEX_KEYWORDS = [
        "对比",
        "区别",
        "比较",
        "分析",
        "总结",
        "总结一下",
        "推荐",
        "建议",
        "哪些",
        "如何",
        "为什么",
        "优缺点",
        "利弊",
        "异同",
        "不同",
        "相同",
        "哪个好",
        "该选",
        "应该选",
        "怎么选",
    ]

    # 多实体连接词
    MULTI_ENTITY_KEYWORDS = ["和", "与", "以及", "还有", "或者", "还是"]

    # 专业相关关键词
    MAJOR_KEYWORDS = [
        "人工智能",
        "计算机",
        "软件工程",
        "数据科学",
        "信息安全",
        "网络工程",
        "物联网",
    ]

    # 协作编排模式：sequential=顺序协作（默认），dag=依赖图分层并行编排（可选开关）
    ORCHESTRATION_SEQUENTIAL = "sequential"
    ORCHESTRATION_DAG = "dag"
    ORCHESTRATION_MODES = (ORCHESTRATION_SEQUENTIAL, ORCHESTRATION_DAG)

    @classmethod
    def should_use_agents(cls, query: str) -> bool:
        """判断是否使用多智能体。

        Args:
            query: 用户问题

        Returns:
            是否使用多智能体
        """
        config = get_config("multi_agent", {})

        # 检查是否启用
        if not config.get("enabled", False):
            return False

        mode = config.get("mode", "auto")

        # 模式判断
        if mode == "never":
            return False
        if mode == "always":
            return True

        # auto模式：根据复杂度判断
        complexity = cls.calculate_complexity(query)
        threshold = config.get("complexity_threshold", 0.6)

        use_agents = complexity > threshold

        logger.info(
            f"路由判断: 复杂度={complexity:.2f}, 阈值={threshold}, 使用多智能体={use_agents}"
        )

        return use_agents

    @classmethod
    def calculate_complexity(cls, query: str) -> float:
        """计算问题复杂度（0-1）。

        复杂度评分规则：
        - 问题长度：>30字 +0.15, >60字 +0.15
        - 复杂关键词：包含 +0.2
        - 多实体：包含连接词 +0.2
        - 多个问题：多个问号 +0.2
        - 多个专业：提及多个专业 +0.2

        Args:
            query: 用户问题

        Returns:
            复杂度分数（0-1）
        """
        score = 0.0

        # 1. 长度因素（长问题通常更复杂）
        if len(query) > 30:
            score += 0.15
        if len(query) > 60:
            score += 0.15

        # 2. 复杂关键词
        for keyword in cls.COMPLEX_KEYWORDS:
            if keyword in query:
                score += 0.2
                break

        # 3. 多实体因素（对比类问题）
        for keyword in cls.MULTI_ENTITY_KEYWORDS:
            if keyword in query:
                score += 0.2
                break

        # 4. 问号数量（多个问题）
        question_marks = query.count("？") + query.count("?")
        if question_marks > 1:
            score += 0.2

        # 5. 多专业提及
        major_count = sum(1 for major in cls.MAJOR_KEYWORDS if major in query)
        if major_count > 1:
            score += 0.2

        return min(score, 1.0)

    @classmethod
    def get_enabled_agents(cls) -> List[str]:
        """获取启用的智能体列表。

        Returns:
            启用的智能体名称列表
        """
        config = get_config("multi_agent", {})
        return config.get("enabled_agents", ["qa"])

    @classmethod
    def get_orchestration(cls) -> str:
        """获取多智能体协作编排模式。

        - sequential：顺序协作（协调器按固定顺序调用 QA/审核/推荐）
        - dag：依赖图分层并行编排（TaskOrchestrator）

        Returns:
            编排模式；配置缺失或取值非法时回退为 sequential。
        """
        mode = get_config("multi_agent.orchestration", cls.ORCHESTRATION_SEQUENTIAL)
        if mode not in cls.ORCHESTRATION_MODES:
            logger.warning(f"未知的编排模式 {mode!r}，回退为 {cls.ORCHESTRATION_SEQUENTIAL}")
            return cls.ORCHESTRATION_SEQUENTIAL
        return str(mode)

    @classmethod
    def get_execution_plan(cls, query: str) -> Dict[str, Any]:
        """生成本次问答的执行计划。

        主问答链路（rag_eval_cache.invoke_rag）只依赖这里的 use_agents 决定走
        纯 RAG 生成还是多智能体，因此这是「多智能体开关」在主链路上的唯一判据。

        Args:
            query: 用户问题

        Returns:
            执行计划，含 use_agents / mode / orchestration / complexity / enabled_agents
        """
        return {
            "use_agents": cls.should_use_agents(query),
            "mode": get_config("multi_agent.mode", "auto"),
            "orchestration": cls.get_orchestration(),
            "complexity": round(cls.calculate_complexity(query), 2),
            "enabled_agents": cls.get_enabled_agents(),
        }

    @classmethod
    def get_routing_info(cls, query: str) -> Dict[str, Any]:
        """获取路由信息（用于调试）。

        Args:
            query: 用户问题

        Returns:
            路由信息字典
        """
        complexity = cls.calculate_complexity(query)
        use_agents = cls.should_use_agents(query)
        enabled_agents = cls.get_enabled_agents()

        return {
            "query": query,
            "complexity": round(complexity, 2),
            "use_agents": use_agents,
            "enabled_agents": enabled_agents,
            "mode": get_config("multi_agent.mode", "auto"),
        }
