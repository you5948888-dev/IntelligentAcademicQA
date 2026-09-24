"""智能体模块。

提供多智能体架构：
- 智能体基类
- 问答智能体
- 文档分析智能体
- 推荐智能体
- 审核智能体
"""

import re
from abc import ABC, abstractmethod
from collections import Counter
from enum import StrEnum
from typing import Any, Dict, List

from ..core import LLMFactory, get_logger

logger = get_logger(__name__)

# 连续汉字串：用于中文关键词抽取（与评估/反思模块保持一致的二元组切分）。
_han_run_re = re.compile(r"[\u4e00-\u9fff]+")
# 句末标点：用于抽取摘要首句。
_sentence_split_re = re.compile(r"[。！？!?\n]")


class AgentRole(StrEnum):
    """智能体角色枚举。"""

    QA = "qa"  # 问答智能体
    DOC_ANALYZER = "doc_analyzer"  # 文档分析智能体
    RECOMMENDER = "recommender"  # 推荐智能体
    REVIEWER = "reviewer"  # 审核智能体


def _extract_upstream_text(dependency_results: Any) -> str:
    """从上游依赖结果中抽取可继续推理的文本。

    编排执行时，下游节点只会拿到自己声明的依赖结果。这里按声明顺序把上游产出的
    answer / retrieved_context / 分析摘要拼成一段文本，作为没有直连检索证据时的兜底。
    """
    if not isinstance(dependency_results, dict):
        return ""

    texts: List[str] = []
    for result in dependency_results.values():
        if not isinstance(result, dict):
            continue

        answer = result.get("answer")
        if isinstance(answer, str) and answer.strip():
            texts.append(answer.strip())
            continue

        retrieved = result.get("retrieved_context")
        if isinstance(retrieved, str) and retrieved.strip():
            texts.append(retrieved.strip())
            continue

        analysis = result.get("analysis")
        if isinstance(analysis, dict):
            summary = analysis.get("summary")
            if isinstance(summary, str) and summary.strip():
                texts.append(summary.strip())

    return "\n\n".join(texts)


class BaseAgent(ABC):
    """智能体基类。"""

    def __init__(self, name: str, role: AgentRole):
        """初始化智能体。

        Args:
            name: 智能体名称
            role: 智能体角色
        """
        self.name = name
        self.role = role
        self.logger = get_logger(f"agent.{name}")

    @abstractmethod
    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """处理输入数据。

        Args:
            input_data: 输入数据

        Returns:
            处理结果
        """
        pass

    def get_info(self) -> Dict[str, Any]:
        """获取智能体信息。"""
        return {
            "name": self.name,
            "role": self.role.value,
        }


class QAAgent(BaseAgent):
    """问答智能体。

    依据调用方传入的检索上下文生成答案；LLM 不可用时回退为检索原文摘录，
    不编造内容。
    """

    ANSWER_PROMPT = (
        "你是学业问答助手。请仅依据下面的参考资料回答问题；"
        "若资料不足以回答，请明确说明，不要编造。\n\n"
        "参考资料：\n{context}\n\n"
        "用户问题：{query}"
    )

    def __init__(self):
        """初始化问答智能体。"""
        super().__init__("QAAgent", AgentRole.QA)

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """处理问答请求。

        Args:
            input_data: 包含 query / retrieval_context / sources 的输入数据

        Returns:
            包含 answer 的结果
        """
        try:
            query = input_data.get("query", "")
            context = input_data.get("retrieval_context", "") or ""
            sources = input_data.get("sources", []) or []
            # 没有直连检索证据时，退而使用上游节点产出的文本，避免生成阶段"失明"。
            if not context:
                context = _extract_upstream_text(input_data.get("dependency_results", {}))

            if not query:
                return {"status": "error", "agent": self.name, "error": "缺少 query 参数"}

            # 编排里的检索节点：检索已由主链路完成，这里只透传证据，不再调用 LLM。
            if input_data.get("stage") == "retrieve":
                return {
                    "status": "success",
                    "agent": self.name,
                    "retrieved_context": context,
                    "sources": sources,
                }

            self.logger.info(f"处理问答: {query[:50]}...")

            return {
                "status": "success",
                "agent": self.name,
                "answer": self._generate_answer(query, context),
                "sources": sources,
            }
        except Exception as e:
            self.logger.error(f"问答处理失败: {e}")
            return {
                "status": "error",
                "agent": self.name,
                "error": str(e),
            }

    def _generate_answer(self, query: str, context: str) -> str:
        """生成答案：优先 LLM，失败则回退为检索原文摘录。"""
        try:
            answer = LLMFactory.get_llm().invoke(
                self.ANSWER_PROMPT.format(context=context.strip() or "（无）", query=query)
            )
            if isinstance(answer, str) and answer.strip():
                return answer.strip()
            self.logger.warning("LLM 返回空答案，回退为检索摘录")
        except Exception as e:
            self.logger.warning(f"LLM 生成失败，回退为检索摘录: {e}")

        if context.strip():
            return f"根据检索到的资料：{context.strip()[:200]}"
        return f"未检索到与“{query}”相关的资料。"


class DocAnalyzerAgent(BaseAgent):
    """文档分析智能体。

    基于词频抽取关键词与主题，摘要取首句，全部为可复现的确定性结果。
    """

    def __init__(self):
        """初始化文档分析智能体。"""
        super().__init__("DocAnalyzerAgent", AgentRole.DOC_ANALYZER)

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """分析文档。

        Args:
            input_data: 包含 document 的输入数据

        Returns:
            包含 analysis 的结果
        """
        try:
            # 待分析文本的取值优先级：显式 document → 主链路的检索证据 → 上游节点产出的文本。
            document = (
                input_data.get("document")
                or input_data.get("retrieval_context")
                or _extract_upstream_text(input_data.get("dependency_results", {}))
                or ""
            )
            if not document.strip():
                return {"status": "error", "agent": self.name, "error": "缺少 document 参数"}

            self.logger.info(f"分析文档: {document[:50]}...")

            keywords = self._extract_keywords(document)
            return {
                "status": "success",
                "agent": self.name,
                "analysis": {
                    "summary": self._summarize(document),
                    "keywords": keywords,
                    "topics": keywords[:3],
                },
            }
        except Exception as e:
            self.logger.error(f"文档分析失败: {e}")
            return {
                "status": "error",
                "agent": self.name,
                "error": str(e),
            }

    @staticmethod
    def _extract_keywords(text: str, top_n: int = 5) -> List[str]:
        """按词频抽取中文关键词（单字独立成词，连续汉字按二元组切分）。"""
        counter: Counter = Counter()
        for run in _han_run_re.findall(text):
            if len(run) == 1:
                counter[run] += 1
            else:
                counter.update(run[i : i + 2] for i in range(len(run) - 1))
        return [word for word, _ in counter.most_common(top_n)]

    @staticmethod
    def _summarize(text: str, max_length: int = 120) -> str:
        """取首个非空句子作为摘要。"""
        for sentence in _sentence_split_re.split(text):
            cleaned = sentence.strip()
            if cleaned:
                return cleaned[:max_length]
        return text.strip()[:max_length]


class RecommenderAgent(BaseAgent):
    """推荐智能体。

    基于对话上下文生成相关问题推荐（复用推荐服务，DB 不可用时由服务层降级为热门问题）。
    """

    def __init__(self):
        """初始化推荐智能体。"""
        super().__init__("RecommenderAgent", AgentRole.RECOMMENDER)

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """生成推荐。

        Args:
            input_data: 包含 context（内含 conversation_id）的输入数据

        Returns:
            包含 recommendations 的结果
        """
        try:
            context = input_data.get("context", {})
            conversation_id = context.get("conversation_id") if isinstance(context, dict) else None

            self.logger.info(f"生成推荐: conversation_id={conversation_id}")

            return {
                "status": "success",
                "agent": self.name,
                "recommendations": self._recommend(conversation_id),
            }
        except Exception as e:
            self.logger.error(f"推荐生成失败: {e}")
            return {
                "status": "error",
                "agent": self.name,
                "error": str(e),
            }

    def _recommend(self, conversation_id: int | None) -> List[str]:
        """调用推荐服务获取相关问题。"""
        from ..services.recommendation_service import RecommendationService

        return RecommendationService.get_recommendations(
            conversation_id=conversation_id,
            limit=3,
        )


class ReviewerAgent(BaseAgent):
    """审核智能体。

    复用反思模块的答案评估器做质量把关，输出真实的有效性、置信度与改进建议，
    使协调器的「审核未通过 → 重新生成」分支真正可达。
    """

    def __init__(self):
        """初始化审核智能体。"""
        super().__init__("ReviewerAgent", AgentRole.REVIEWER)
        self._evaluator = None

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """审核回答。

        Args:
            input_data: 包含 answer / query / context 的输入数据

        Returns:
            包含 review 的结果
        """
        try:
            answer = input_data.get("answer", "")
            query = input_data.get("query", "")
            context = input_data.get("context", "") or ""

            self.logger.info(f"审核回答: {answer[:50]}...")

            result = self._get_evaluator().evaluate(
                query=query,
                answer=answer,
                contexts=[context] if context else [],
            )

            return {
                "status": "success",
                "agent": self.name,
                "review": {
                    "is_valid": not result.need_regenerate,
                    "confidence": round(result.quality_score / 100, 2),
                    "suggestions": result.suggestions,
                    "issues": result.issues,
                    "quality_level": result.quality_level.value,
                },
            }
        except Exception as e:
            self.logger.error(f"审核失败: {e}")
            return {
                "status": "error",
                "agent": self.name,
                "error": str(e),
            }

    def _get_evaluator(self):
        """惰性获取评估器，避免与反思模块产生导入环。"""
        if self._evaluator is None:
            from ..reflection import AnswerEvaluator

            self._evaluator = AnswerEvaluator()
        return self._evaluator
