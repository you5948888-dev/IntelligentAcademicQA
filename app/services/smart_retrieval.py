"""
智能检索服务

功能：
1. 用户画像感知
2. 场景自动识别
3. 多维度过滤
4. 个性化回答
"""

from typing import List, Dict, Any, Optional
from ..models.user_profile import (
    UserProfile, QueryContext, ScenarioDetector, RetrievalFilter,
    StudentLevel, DocType, QueryScenario,
)
from ..core import get_logger

logger = get_logger(__name__)


class SmartRetrievalService:
    """智能检索服务"""
    
    def __init__(self, vectorstore, llm):
        self.vectorstore = vectorstore
        self.llm = llm
    
    def retrieve(
        self,
        query: str,
        user_profile: Optional[UserProfile] = None,
        conversation_history: List[Dict] = None,
        top_k: int = 6,
    ) -> Dict[str, Any]:
        """智能检索
        
        Args:
            query: 用户问题
            user_profile: 用户画像
            conversation_history: 对话历史
            top_k: 返回数量
        
        Returns:
            检索结果
        """
        # 1. 分析查询
        context = ScenarioDetector.analyze_query(query, user_profile)
        context.conversation_history = conversation_history or []
        
        logger.info(f"查询分析: 场景={context.scenario}, 学生层次={context.student_level}, 文档类型={context.doc_type}")
        
        # 2. 构建过滤条件
        filters = RetrievalFilter.build_filter(context)
        
        # 3. 根据场景选择检索策略
        if context.scenario == QueryScenario.COMPARISON:
            results = self._comparison_retrieval(query, context, filters, top_k)
        elif context.scenario == QueryScenario.PROCESS_INQUIRY:
            results = self._process_retrieval(query, context, filters, top_k)
        elif context.scenario == QueryScenario.PERSONALIZED:
            results = self._personalized_retrieval(query, context, filters, top_k)
        elif context.scenario == QueryScenario.DECISION_SUPPORT:
            results = self._decision_support_retrieval(query, context, filters, top_k)
        else:
            results = self._simple_retrieval(query, context, filters, top_k)
        
        # 4. 添加上下文信息
        results["context"] = {
            "scenario": context.scenario.value if context.scenario else None,
            "student_level": context.student_level.value if context.student_level else None,
            "doc_type": context.doc_type.value if context.doc_type else None,
            "filters_applied": filters,
        }
        
        return results
    
    def _simple_retrieval(
        self,
        query: str,
        context: QueryContext,
        filters: Dict[str, Any],
        top_k: int,
    ) -> Dict[str, Any]:
        """简单检索"""
        # 基础向量检索
        results = self.vectorstore.similarity_search(
            query,
            k=top_k,
            filter=filters if filters else None,
        )
        
        return {
            "documents": results,
            "strategy": "simple",
        }
    
    def _comparison_retrieval(
        self,
        query: str,
        context: QueryContext,
        filters: Dict[str, Any],
        top_k: int,
    ) -> Dict[str, Any]:
        """对比检索
        
        对比查询需要检索多个实体的信息
        """
        logger.info("使用对比检索策略")
        
        # 提取对比实体
        entities = self._extract_comparison_entities(query)
        
        all_documents = []
        for entity in entities:
            # 为每个实体单独检索
            entity_query = f"{entity} {query}"
            results = self.vectorstore.similarity_search(
                entity_query,
                k=top_k // 2 + 1,
                filter=filters if filters else None,
            )
            all_documents.extend(results)
        
        # 去重
        seen = set()
        unique_documents = []
        for doc in all_documents:
            doc_id = doc.metadata.get("source", "") + str(doc.metadata.get("page", ""))
            if doc_id not in seen:
                seen.add(doc_id)
                unique_documents.append(doc)
        
        return {
            "documents": unique_documents[:top_k],
            "strategy": "comparison",
            "entities": entities,
        }
    
    def _process_retrieval(
        self,
        query: str,
        context: QueryContext,
        filters: Dict[str, Any],
        top_k: int,
    ) -> Dict[str, Any]:
        """流程检索
        
        流程类问题需要检索流程说明文档
        """
        logger.info("使用流程检索策略")
        
        # 添加流程相关关键词
        process_keywords = ["流程", "步骤", "办理", "申请", "如何"]
        enhanced_query = query
        
        for keyword in process_keywords:
            if keyword not in query:
                enhanced_query = f"{keyword} {enhanced_query}"
                break
        
        # 扩大检索范围
        results = self.vectorstore.similarity_search(
            enhanced_query,
            k=top_k + 2,
            filter=filters if filters else None,
        )
        
        return {
            "documents": results,
            "strategy": "process",
        }
    
    def _personalized_retrieval(
        self,
        query: str,
        context: QueryContext,
        filters: Dict[str, Any],
        top_k: int,
    ) -> Dict[str, Any]:
        """个性化检索
        
        结合用户画像进行检索
        """
        logger.info("使用个性化检索策略")
        
        # 根据用户画像增强查询
        enhanced_query = query
        
        if context.user_profile:
            # 添加学生层次
            if context.user_profile.student_level:
                level_name = {
                    StudentLevel.UNDERGRADUATE: "本科",
                    StudentLevel.GRADUATE: "研究生",
                    StudentLevel.DOCTORAL: "博士",
                    StudentLevel.COLLEGE_UPGRADE: "专升本",
                }.get(context.user_profile.student_level, "")
                
                if level_name and level_name not in query:
                    enhanced_query = f"{level_name} {enhanced_query}"
            
            # 添加专业
            if context.user_profile.major and context.user_profile.major not in query:
                enhanced_query = f"{context.user_profile.major} {enhanced_query}"
        
        results = self.vectorstore.similarity_search(
            enhanced_query,
            k=top_k,
            filter=filters if filters else None,
        )
        
        return {
            "documents": results,
            "strategy": "personalized",
            "user_context": {
                "student_level": context.user_profile.student_level.value if context.user_profile and context.user_profile.student_level else None,
                "major": context.user_profile.major if context.user_profile else None,
            },
        }
    
    def _decision_support_retrieval(
        self,
        query: str,
        context: QueryContext,
        filters: Dict[str, Any],
        top_k: int,
    ) -> Dict[str, Any]:
        """决策支持检索
        
        决策类问题需要多维度信息
        """
        logger.info("使用决策支持检索策略")
        
        # 检索多维度信息
        dimensions = ["优势", "劣势", "就业", "前景", "课程", "要求"]
        
        all_documents = []
        
        # 基础检索
        results = self.vectorstore.similarity_search(
            query,
            k=top_k // 2,
            filter=filters if filters else None,
        )
        all_documents.extend(results)
        
        # 维度检索
        for dim in dimensions[:2]:
            dim_query = f"{query} {dim}"
            results = self.vectorstore.similarity_search(
                dim_query,
                k=top_k // 3,
                filter=filters if filters else None,
            )
            all_documents.extend(results)
        
        # 去重
        seen = set()
        unique_documents = []
        for doc in all_documents:
            doc_id = doc.metadata.get("source", "") + str(doc.metadata.get("page", ""))
            if doc_id not in seen:
                seen.add(doc_id)
                unique_documents.append(doc)
        
        return {
            "documents": unique_documents[:top_k],
            "strategy": "decision_support",
        }
    
    def _extract_comparison_entities(self, query: str) -> List[str]:
        """提取对比实体"""
        import re
        
        # 提取专业名称
        major_pattern = r"(人工智能|计算机科学|软件工程|数据科学|信息安全|网络工程|物联网)"
        majors = re.findall(major_pattern, query)
        
        # 提取学院名称
        college_pattern = r"(水利学院|计算机学院|信息工程学院|电气工程学院)"
        colleges = re.findall(college_pattern, query)
        
        entities = majors + colleges
        
        # 如果没有提取到，尝试其他方法
        if not entities:
            # 使用分词提取关键词
            words = query.replace("和", " ").replace("与", " ").replace("、", " ").split()
            entities = [w for w in words if len(w) >= 2][:3]
        
        return entities if entities else [query]


# 便捷函数
def smart_retrieve(
    query: str,
    user_id: Optional[str] = None,
    vectorstore=None,
    llm=None,
    top_k: int = 6,
) -> Dict[str, Any]:
    """智能检索便捷函数"""
    from ..models.user_profile import get_user_profile
    
    user_profile = get_user_profile(user_id) if user_id else None
    
    service = SmartRetrievalService(vectorstore, llm)
    return service.retrieve(query, user_profile, top_k=top_k)
