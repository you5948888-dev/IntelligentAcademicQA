"""
GraphRAG风格的知识图谱自动构建。

参考Microsoft GraphRAG：
- 实体抽取
- 关系抽取
- 社区检测
- 摘要生成
"""

import re
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass

from ..core import get_logger

logger = get_logger(__name__)


@dataclass
class Entity:
    """实体"""
    name: str
    type: str  # person, organization, location, concept, etc.
    properties: Dict[str, Any] = None


@dataclass
class Relation:
    """关系"""
    source: str
    target: str
    type: str
    weight: float = 1.0


@dataclass
class ExtractionResult:
    """抽取结果"""
    entities: List[Entity]
    relations: List[Relation]


class EntityExtractor:
    """实体抽取器"""
    
    # 实体类型模式
    ENTITY_PATTERNS = {
        "major": [
            r"[\u4e00-\u9fff]+专业",
            r"[\u4e00-\u9fff]+工程",
        ],
        "course": [
            r"[\u4e00-\u9fff]+课",
            r"[\u4e00-\u9fff]+学",
        ],
        "college": [
            r"[\u4e00-\u9fff]+学院",
            r"[\u4e00-\u9fff]+大学",
        ],
        "concept": [
            r"学分",
            r"绩点",
            r"毕业",
            r"学位",
        ],
    }
    
    @classmethod
    def extract(cls, text: str) -> List[Entity]:
        """从文本中抽取实体"""
        entities = []
        seen = set()
        
        for entity_type, patterns in cls.ENTITY_PATTERNS.items():
            for pattern in patterns:
                matches = re.findall(pattern, text)
                for match in matches:
                    if match not in seen:
                        seen.add(match)
                        entities.append(Entity(
                            name=match,
                            type=entity_type,
                        ))
        
        return entities


class RelationExtractor:
    """关系抽取器"""
    
    # 关系模式
    RELATION_PATTERNS = [
        # 属于关系
        (r"([\u4e00-\u9fff]+专业).*?属于.*?([\u4e00-\u9fff]+学院)", "BELONGS_TO"),
        (r"([\u4e00-\u9fff]+学院).*?([\u4e00-\u9fff]+专业)", "CONTAINS"),
        
        # 包含关系
        (r"([\u4e00-\u9fff]+专业).*?包含.*?([\u4e00-\u9fff]+课)", "CONTAINS"),
        (r"([\u4e00-\u9fff]+专业).*?([\u4e00-\u9fff]+课)", "CONTAINS"),
        
        # 先修关系
        (r"([\u4e00-\u9fff]+课).*?先修.*?([\u4e00-\u9fff]+课)", "PREREQUISITE"),
        (r"([\u4e00-\u9fff]+课).*?需要.*?([\u4e00-\u9fff]+课)", "PREREQUISITE"),
        
        # 要求关系
        (r"([\u4e00-\u9fff]+).*?要求.*?(\d+学分)", "REQUIRES"),
    ]
    
    @classmethod
    def extract(cls, text: str) -> List[Relation]:
        """从文本中抽取关系"""
        relations = []
        
        for pattern, relation_type in cls.RELATION_PATTERNS:
            matches = re.findall(pattern, text)
            for match in matches:
                if len(match) >= 2:
                    relations.append(Relation(
                        source=match[0],
                        target=match[1],
                        type=relation_type,
                    ))
        
        return relations


class GraphBuilder:
    """知识图谱构建器"""
    
    def __init__(self):
        self.entity_extractor = EntityExtractor()
        self.relation_extractor = RelationExtractor()
    
    def build_from_text(self, text: str) -> ExtractionResult:
        """从文本构建知识图谱"""
        # 1. 抽取实体
        entities = self.entity_extractor.extract(text)
        
        # 2. 抽取关系
        relations = self.relation_extractor.extract(text)
        
        # 3. 过滤和去重
        entities = self._deduplicate_entities(entities)
        relations = self._filter_relations(relations, entities)
        
        return ExtractionResult(
            entities=entities,
            relations=relations,
        )
    
    def build_from_document(self, content: str, metadata: Dict[str, Any] = None) -> ExtractionResult:
        """从文档构建知识图谱"""
        # 分段处理
        paragraphs = content.split("\n\n")
        
        all_entities = []
        all_relations = []
        
        for para in paragraphs:
            result = self.build_from_text(para)
            all_entities.extend(result.entities)
            all_relations.extend(result.relations)
        
        # 去重
        all_entities = self._deduplicate_entities(all_entities)
        all_relations = self._deduplicate_relations(all_relations)
        
        return ExtractionResult(
            entities=all_entities,
            relations=all_relations,
        )
    
    def _deduplicate_entities(self, entities: List[Entity]) -> List[Entity]:
        """去重实体"""
        seen = set()
        unique = []
        
        for entity in entities:
            key = (entity.name, entity.type)
            if key not in seen:
                seen.add(key)
                unique.append(entity)
        
        return unique
    
    def _deduplicate_relations(self, relations: List[Relation]) -> List[Relation]:
        """去重关系"""
        seen = set()
        unique = []
        
        for rel in relations:
            key = (rel.source, rel.target, rel.type)
            if key not in seen:
                seen.add(key)
                unique.append(rel)
        
        return unique
    
    def _filter_relations(self, relations: List[Relation], entities: List[Entity]) -> List[Relation]:
        """过滤关系（只保留实体存在的关系）"""
        entity_names = {e.name for e in entities}
        return [r for r in relations if r.source in entity_names and r.target in entity_names]


class GraphRAGEngine:
    """GraphRAG引擎
    
    融合知识图谱和RAG
    """
    
    def __init__(self, vectorstore=None, knowledge_graph=None):
        self.vectorstore = vectorstore
        self.knowledge_graph = knowledge_graph
        self.graph_builder = GraphBuilder()
    
    def index_document(self, content: str, metadata: Dict[str, Any] = None):
        """索引文档（构建知识图谱 + 向量索引）"""
        # 1. 构建知识图谱
        graph_result = self.graph_builder.build_from_document(content, metadata)
        
        logger.info(f"抽取实体: {len(graph_result.entities)}, 关系: {len(graph_result.relations)}")
        
        # 2. 存入知识图谱
        if self.knowledge_graph:
            for entity in graph_result.entities:
                self.knowledge_graph.add_entity(entity)
            for relation in graph_result.relations:
                self.knowledge_graph.add_relation(relation)
        
        # 3. 向量索引（由RAG管道处理）
        
        return graph_result
    
    def query(self, question: str) -> Dict[str, Any]:
        """查询（融合知识图谱和RAG）"""
        # 1. 分析问题
        analysis = self._analyze_question(question)
        
        # 2. 知识图谱查询
        kg_results = []
        if analysis.get("use_kg"):
            kg_results = self._query_knowledge_graph(question, analysis)
        
        # 3. RAG查询
        rag_results = []
        if analysis.get("use_rag"):
            rag_results = self._query_rag(question, analysis)
        
        # 4. 融合结果
        return self._merge_results(kg_results, rag_results, analysis)
    
    def _analyze_question(self, question: str) -> Dict[str, Any]:
        """分析问题"""
        # 简化实现
        kg_keywords = ["有哪些", "课程", "先修", "属于", "对比"]
        rag_keywords = ["要求", "如何", "怎么", "政策"]
        
        use_kg = any(kw in question for kw in kg_keywords)
        use_rag = any(kw in question for kw in rag_keywords)
        
        return {
            "use_kg": use_kg,
            "use_rag": use_rag or not use_kg,  # 默认使用RAG
            "entities": self._extract_entities(question),
        }
    
    def _extract_entities(self, text: str) -> List[str]:
        """提取实体"""
        patterns = [
            r"[\u4e00-\u9fff]+专业",
            r"[\u4e00-\u9fff]+学院",
            r"[\u4e00-\u9fff]+课",
        ]
        
        entities = []
        for pattern in patterns:
            entities.extend(re.findall(pattern, text))
        
        return entities
    
    def _query_knowledge_graph(self, question: str, analysis: Dict) -> List[Dict]:
        """查询知识图谱"""
        if not self.knowledge_graph:
            return []
        
        results = []
        for entity in analysis.get("entities", []):
            info = self.knowledge_graph.get_major_info(entity)
            if "error" not in info:
                results.append(info)
        
        return results
    
    def _query_rag(self, question: str, analysis: Dict) -> List[Dict]:
        """查询RAG"""
        # 由RAG管道处理
        return []
    
    def _merge_results(
        self,
        kg_results: List[Dict],
        rag_results: List[Dict],
        analysis: Dict,
    ) -> Dict[str, Any]:
        """融合结果"""
        return {
            "kg_results": kg_results,
            "rag_results": rag_results,
            "analysis": analysis,
        }


# 便捷函数
def build_graph_from_document(content: str) -> ExtractionResult:
    """从文档构建知识图谱"""
    builder = GraphBuilder()
    return builder.build_from_document(content)
