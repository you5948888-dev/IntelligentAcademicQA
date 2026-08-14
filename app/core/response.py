"""统一响应格式。"""

from typing import Any, Optional, Dict
from pydantic import BaseModel
from fastapi.responses import JSONResponse


class ApiResponse:
    """统一API响应"""
    
    @staticmethod
    def success(
        data: Any = None,
        message: str = "success",
        code: int = 200,
    ) -> JSONResponse:
        """成功响应"""
        return JSONResponse(
            status_code=code,
            content={
                "status": "success",
                "message": message,
                "data": data,
            }
        )
    
    @staticmethod
    def error(
        message: str = "error",
        code: int = 400,
        detail: Any = None,
        error_code: int = None,
    ) -> JSONResponse:
        """错误响应"""
        content = {
            "status": "error",
            "message": message,
        }
        if detail:
            content["detail"] = detail
        if error_code:
            content["error_code"] = error_code
        
        return JSONResponse(
            status_code=code,
            content=content,
        )
    
    @staticmethod
    def paginated(
        data: list,
        total: int,
        page: int = 1,
        page_size: int = 20,
        message: str = "success",
    ) -> JSONResponse:
        """分页响应"""
        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "message": message,
                "data": data,
                "pagination": {
                    "total": total,
                    "page": page,
                    "page_size": page_size,
                    "total_pages": (total + page_size - 1) // page_size,
                },
            }
        )


def validate_request(data: dict, required_fields: list) -> Optional[str]:
    """验证请求数据
    
    Args:
        data: 请求数据
        required_fields: 必需字段列表
    
    Returns:
        错误信息或None
    """
    for field in required_fields:
        if field not in data or data[field] is None:
            return f"缺少必需字段: {field}"
    return None


def sanitize_input(text: str, max_length: int = 10000) -> str:
    """清理输入文本"""
    if not text:
        return ""
    
    # 去除首尾空白
    text = text.strip()
    
    # 限制长度
    if len(text) > max_length:
        text = text[:max_length]
    
    return text
