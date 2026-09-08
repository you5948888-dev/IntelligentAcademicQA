"""混合检索服务。

融合RAG和知识图谱：
- 问题分析
- 策略选择
- 结果融合
"""

from enum import StrEnum
from typing import Any, Dict, List

from ..core import get_logger
from ..knowledge_graph import compare_majors, get_major_info, recommend_courses

logger = get_logger(__name__)


class RetrievalStrategy(StrEnum):
    """检索策略"""

    RAG = "rag"  # 纯RAG
    KNOWLEDGE_GRAPH = "kg"  # 知识图谱
    HYBRID = "hybrid"  # 混合


class QueryAnalyzer:
    """问题分析器"""

    # 知识图谱关键词
    KG_KEYWORDS = [
        "有哪些",
        "什么课",
        "课程",
        "先修",
        "属于",
        "包含",
        "对比",
        "区别",
        "不同",
        "差异",
        "关系",
        "路径",
    ]

    # RAG关键词
    RAG_KEYWORDS = [
        "要求",
        "规定",
        "如何",
        "怎么",
        "流程",
        "政策",
        "条件",
        "标准",
        "办法",
        "说明",
        "介绍",
    ]

    # 实体关键词
    ENTITY_KEYWORDS = [
        "人工智能",
        "计算机科学",
        "软件工程",
        "数据科学",
        "水利学院",
        "计算机学院",
        "电气工程学院",
        "数据结构",
        "机器学习",
        "深度学习",
    ]

    @classmethod
    def analyze(cls, query: str) -> Dict[str, Any]:
        """分析问题

        Returns:
            {
                "strategy": "rag" | "kg" | "hybrid",
                "entities": ["人工智能", "数据结构"],
                "intent": "query" | "compare" | "recommend",
                "confidence": 0.8
            }
        """
        # 1. 提取实体
        entities = cls._extract_entities(query)

        # 2. 判断关键词
        has_kg = any(kw in query for kw in cls.KG_KEYWORDS)
        has_rag = any(kw in query for kw in cls.RAG_KEYWORDS)

        # 3. 判断意图
        intent = cls._detect_intent(query)

        # 4. 选择策略
        strategy = cls._select_strategy(query, entities, has_kg, has_rag, intent)

        # 5. 计算置信度
        confidence = cls._calculate_confidence(entities, has_kg, has_rag)

        return {
            "strategy": strategy,
            "entities": entities,
            "intent": intent,
            "confidence": confidence,
        }

    @classmethod
    def _extract_entities(cls, query: str) -> List[str]:
        """提取实体"""
        entities = []
        for keyword in cls.ENTITY_KEYWORDS:
            if keyword in query:
                entities.append(keyword)
        return entities

    @classmethod
    def _detect_intent(cls, query: str) -> str:
        """检测意图"""
        if any(kw in query for kw in ["对比", "区别", "不同"]):
            return "compare"
        elif any(kw in query for kw in ["推荐", "建议", "选"]):
            return "recommend"
        else:
            return "query"

    @classmethod
    def _select_strategy(
        cls,
        query: str,
        entities: List[str],
        has_kg: bool,
        has_rag: bool,
        intent: str,
    ) -> str:
        """选择检索策略"""

        # 1. 对比类问题 → 混合
        if intent == "compare" and len(entities) >= 2:
            return RetrievalStrategy.HYBRID

        # 2. 推荐类问题 → 混合
        if intent == "recommend":
            return RetrievalStrategy.HYBRID

        # 3. 有实体 + 知识图谱关键词 → 知识图谱
        if entities and has_kg:
            return RetrievalStrategy.KNOWLEDGE_GRAPH

        # 4. 有文档关键词 → RAG
        if has_rag:
            return RetrievalStrategy.RAG

        # 5. 默认RAG
        return RetrievalStrategy.RAG

    @classmethod
    def _calculate_confidence(
        cls,
        entities: List[str],
        has_kg: bool,
        has_rag: bool,
    ) -> float:
        """计算置信度"""
        score = 0.5

        if entities:
            score += 0.2
        if has_kg:
            score += 0.15
        if has_rag:
            score += 0.15

        return min(score, 1.0)


class HybridRetrievalService:
    """混合检索服务"""

    def __init__(self, vectorstore=None, llm=None):
        self.vectorstore = vectorstore
        self.llm = llm
        self.analyzer = QueryAnalyzer()

    def retrieve(
        self,
        query: str,
        context: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """混合检索

        Args:
            query: 用户问题
            context: 上下文

        Returns:
            检索结果
        """
        # 1. 分析问题
        analysis = self.analyzer.analyze(query)
        strategy = analysis["strategy"]
        entities = analysis["entities"]

        logger.info(f"检索策略: {strategy}, 实体: {entities}")

        # 2. 根据策略检索
        if strategy == RetrievalStrategy.KNOWLEDGE_GRAPH:
            return self._kg_retrieve(query, entities, analysis)
        elif strategy == RetrievalStrategy.HYBRID:
            return self._hybrid_retrieve(query, entities, analysis)
        else:
            return self._rag_retrieve(query, analysis)

    def _kg_retrieve(
        self,
        query: str,
        entities: List[str],
        analysis: Dict[str, Any],
    ) -> Dict[str, Any]:
        """知识图谱检索"""
        logger.info("使用知识图谱检索")

        results = []

        # 根据意图调用不同方法
        if analysis["intent"] == "compare" and len(entities) >= 2:
            # 对比查询
            comparison = compare_majors(entities[0], entities[1])
            results.append(
                {
                    "type": "comparison",
                    "content": comparison,
                    "source": "knowledge_graph",
                }
            )
        elif analysis["intent"] == "recommend":
            # 推荐查询
            if entities:
                courses = recommend_courses(entities[0])
                results.append(
                    {
                        "type": "recommendation",
                        "content": courses,
                        "source": "knowledge_graph",
                    }
                )
        else:
            # 普通查询
            for entity in entities:
                info = get_major_info(entity)
                if "error" not in info:
                    results.append(
                        {
                            "type": "major_info",
                            "content": info,
                            "source": "knowledge_graph",
                        }
                    )

        return {
            "strategy": "knowledge_graph",
            "results": results,
            "entities": entities,
        }

    def _rag_retrieve(
        self,
        query: str,
        analysis: Dict[str, Any],
    ) -> Dict[str, Any]:
        """RAG检索"""
        logger.info("使用RAG检索")

        # 这里应该调用实际的RAG检索
        # 暂时返回模拟结果
        return {
            "strategy": "rag",
            "results": [],
            "query": query,
        }

    def _hybrid_retrieve(
        self,
        query: str,
        entities: List[str],
        analysis: Dict[str, Any],
    ) -> Dict[str, Any]:
        """混合检索"""
        logger.info("使用混合检索")

        # 1. 知识图谱检索
        kg_results = self._kg_retrieve(query, entities, analysis)

        # 2. RAG检索
        rag_results = self._rag_retrieve(query, analysis)

        # 3. 融合结果
        return {
            "strategy": "hybrid",
            "kg_results": kg_results,
            "rag_results": rag_results,
            "entities": entities,
        }


# 便捷函数
def analyze_query(query: str) -> Dict[str, Any]:
    """分析查询"""
    return QueryAnalyzer.analyze(query)


def hybrid_retrieve(query: str, **kwargs) -> Dict[str, Any]:
    """混合检索"""
    service = HybridRetrievalService()
    return service.retrieve(query, **kwargs)
