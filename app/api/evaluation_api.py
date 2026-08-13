"""评估API路由。"""

from typing import List, Optional
from pydantic import BaseModel, Field

from fastapi import APIRouter, HTTPException

from ..evaluation import RAGEvaluator, EvalSample, evaluate_rag
from ..core import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/evaluation", tags=["RAG评估"])


class EvaluateRequest(BaseModel):
    """评估请求。"""
    query: str = Field(..., description="用户问题")
    answer: str = Field(..., description="生成的答案")
    contexts: List[str] = Field(..., description="检索到的上下文")
    ground_truth: Optional[str] = Field(None, description="标准答案")


class EvaluateBatchRequest(BaseModel):
    """批量评估请求。"""
    samples: List[EvaluateRequest]


@router.post("/evaluate", summary="评估RAG结果")
async def evaluate_single(request: EvaluateRequest):
    """评估单个RAG结果。"""
    try:
        result = evaluate_rag(
            query=request.query,
            answer=request.answer,
            contexts=request.contexts,
            ground_truth=request.ground_truth,
        )
        return {"status": "success", "data": result}
    except Exception as e:
        logger.error(f"评估失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/evaluate/batch", summary="批量评估")
async def evaluate_batch(request: EvaluateBatchRequest):
    """批量评估RAG结果。"""
    try:
        evaluator = RAGEvaluator()
        
        samples = [
            EvalSample(
                query=s.query,
                answer=s.answer,
                contexts=s.contexts,
                ground_truth=s.ground_truth,
            )
            for s in request.samples
        ]
        
        result = evaluator.evaluate_batch(samples)
        return {"status": "success", "data": result}
    except Exception as e:
        logger.error(f"批量评估失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/metrics", summary="获取评估指标说明")
async def get_metrics():
    """获取评估指标说明。"""
    return {
        "status": "success",
        "data": {
            "retrieval_metrics": {
                "context_relevancy": "上下文与问题的相关性 (0-1)",
                "context_precision": "检索结果的精确度 (0-1)",
                "context_recall": "上下文对答案的覆盖率 (0-1)",
            },
            "generation_metrics": {
                "faithfulness": "答案是否基于上下文，无幻觉 (0-1)",
                "answer_relevancy": "答案与问题的相关性 (0-1)",
                "correctness": "答案正确性，需要标准答案 (0-1)",
            },
            "overall_score": "综合分数（加权平均）",
        }
    }
