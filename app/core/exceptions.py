"""异常工厂模块。

提供统一的异常处理机制：
- 自定义异常体系
- 异常分类与编码
- 统一错误响应格式
- 异常堆栈追踪
"""

from typing import Any, Optional
from fastapi.responses import JSONResponse


class ErrorCode:
    """错误码定义。"""
    
    # 通用错误 (1xxx)
    UNKNOWN_ERROR = 1000
    INVALID_PARAMS = 1001
    NOT_FOUND = 1002
    UNAUTHORIZED = 1003
    FORBIDDEN = 1004
    RATE_LIMITED = 1005
    
    # 业务错误 (2xxx)
    QUERY_TOO_LONG = 2001
    QUERY_EMPTY = 2002
    DOCUMENT_NOT_FOUND = 2003
    DOCUMENT_PARSE_ERROR = 2004
    KNOWLEDGE_BASE_ERROR = 2005
    
    # LLM错误 (3xxx)
    LLM_TIMEOUT = 3001
    LLM_RATE_LIMIT = 3002
    LLM_INVALID_RESPONSE = 3003
    LLM_API_ERROR = 3004
    
    # 检索错误 (4xxx)
    RETRIEVAL_ERROR = 4001
    VECTORSTORE_ERROR = 4002
    RERANKER_ERROR = 4003
    
    # 系统错误 (5xxx)
    DATABASE_ERROR = 5001
    CACHE_ERROR = 5002
    CONFIG_ERROR = 5003
    EXTERNAL_SERVICE_ERROR = 5004


class BaseException(Exception):
    """基础异常类。"""
    
    def __init__(
        self,
        message: str,
        code: int = ErrorCode.UNKNOWN_ERROR,
        status_code: int = 500,
        detail: Optional[Any] = None,
    ):
        """初始化异常。
        
        Args:
            message: 错误消息
            code: 错误码
            status_code: HTTP状态码
 detail: 详细信息
        """
        self.message = message
        self.code = code
        self.status_code = status_code
        self.detail = detail
        super().__init__(message)
    
    def to_dict(self) -> dict[str, Any]:
        """转换为字典格式。"""
        result = {
            "status": "error",
            "code": self.code,
            "message": self.message,
        }
        if self.detail is not None:
            result["detail"] = self.detail
        return result
    
    def to_response(self) -> JSONResponse:
        """转换为FastAPI JSONResponse。"""
        return JSONResponse(
            status_code=self.status_code,
            content=self.to_dict()
        )


class BusinessException(BaseException):
    """业务异常。"""
    
    def __init__(
        self,
        message: str,
        code: int = ErrorCode.UNKNOWN_ERROR,
        detail: Optional[Any] = None,
    ):
        super().__init__(message, code, 400, detail)


class NotFoundException(BaseException):
    """资源不存在异常。"""
    
    def __init__(
        self,
        message: str = "资源不存在",
        code: int = ErrorCode.NOT_FOUND,
        detail: Optional[Any] = None,
    ):
        super().__init__(message, code, 404, detail)


class UnauthorizedException(BaseException):
    """未授权异常。"""
    
    def __init__(
        self,
        message: str = "未授权访问",
        code: int = ErrorCode.UNAUTHORIZED,
        detail: Optional[Any] = None,
    ):
        super().__init__(message, code, 401, detail)


class ForbiddenException(BaseException):
    """禁止访问异常。"""
    
    def __init__(
        self,
        message: str = "禁止访问",
        code: int = ErrorCode.FORBIDDEN,
        detail: Optional[Any] = None,
    ):
        super().__init__(message, code, 403, detail)


class RateLimitException(BaseException):
    """限流异常。"""
    
    def __init__(
        self,
        message: str = "请求过于频繁，请稍后重试",
        code: int = ErrorCode.RATE_LIMITED,
        detail: Optional[Any] = None,
    ):
        super().__init__(message, code, 429, detail)


class ValidationException(BusinessException):
    """参数验证异常。"""
    
    def __init__(
        self,
        message: str = "参数验证失败",
        code: int = ErrorCode.INVALID_PARAMS,
        detail: Optional[Any] = None,
    ):
        super().__init__(message, code, detail)


class LLMException(BaseException):
    """LLM服务异常。"""
    
    def __init__(
        self,
        message: str = "LLM服务异常",
        code: int = ErrorCode.LLM_API_ERROR,
        detail: Optional[Any] = None,
    ):
        super().__init__(message, code, 503, detail)


class RetrievalException(BaseException):
    """检索异常。"""
    
    def __init__(
        self,
        message: str = "检索服务异常",
        code: int = ErrorCode.RETRIEVAL_ERROR,
        detail: Optional[Any] = None,
    ):
        super().__init__(message, code, 500, detail)


class DatabaseException(BaseException):
    """数据库异常。"""
    
    def __init__(
        self,
        message: str = "数据库异常",
        code: int = ErrorCode.DATABASE_ERROR,
        detail: Optional[Any] = None,
    ):
        super().__init__(message, code, 500, detail)


class ExceptionFactory:
    """异常工厂类。
    
    使用示例：
        # 抛出业务异常
        raise ExceptionFactory.business("查询不能为空", ErrorCode.QUERY_EMPTY)
        
        # 抛出未找到异常
        raise ExceptionFactory.not_found("文档不存在", detail={"doc_id": "123"})
        
        # 包装未知异常
        try:
            risky_operation()
        except Exception as e:
            raise ExceptionFactory.wrap_exception(e)
    """
    
    @staticmethod
    def business(
        message: str,
        code: int = ErrorCode.UNKNOWN_ERROR,
        detail: Optional[Any] = None,
    ) -> BusinessException:
        """创建业务异常。"""
        return BusinessException(message, code, detail)
    
    @staticmethod
    def not_found(
        message: str = "资源不存在",
        code: int = ErrorCode.NOT_FOUND,
        detail: Optional[Any] = None,
    ) -> NotFoundException:
        """创建未找到异常。"""
        return NotFoundException(message, code, detail)
    
    @staticmethod
    def unauthorized(
        message: str = "未授权访问",
        code: int = ErrorCode.UNAUTHORIZED,
        detail: Optional[Any] = None,
    ) -> UnauthorizedException:
        """创建未授权异常。"""
        return UnauthorizedException(message, code, detail)
    
    @staticmethod
    def forbidden(
        message: str = "禁止访问",
        code: int = ErrorCode.FORBIDDEN,
        detail: Optional[Any] = None,
    ) -> ForbiddenException:
        """创建禁止访问异常。"""
        return ForbiddenException(message, code, detail)
    
    @staticmethod
    def rate_limited(
        message: str = "请求过于频繁，请稍后重试",
        code: int = ErrorCode.RATE_LIMITED,
        detail: Optional[Any] = None,
    ) -> RateLimitException:
        """创建限流异常。"""
        return RateLimitException(message, code, detail)
    
    @staticmethod
    def validation(
        message: str = "参数验证失败",
        code: int = ErrorCode.INVALID_PARAMS,
        detail: Optional[Any] = None,
    ) -> ValidationException:
        """创建验证异常。"""
        return ValidationException(message, code, detail)
    
    @staticmethod
    def llm_error(
        message: str = "LLM服务异常",
        code: int = ErrorCode.LLM_API_ERROR,
        detail: Optional[Any] = None,
    ) -> LLMException:
        """创建LLM异常。"""
        return LLMException(message, code, detail)
    
    @staticmethod
    def retrieval_error(
        message: str = "检索服务异常",
        code: int = ErrorCode.RETRIEVAL_ERROR,
        detail: Optional[Any] = None,
    ) -> RetrievalException:
        """创建检索异常。"""
        return RetrievalException(message, code, detail)
    
    @staticmethod
    def database_error(
        message: str = "数据库异常",
        code: int = ErrorCode.DATABASE_ERROR,
        detail: Optional[Any] = None,
    ) -> DatabaseException:
        """创建数据库异常。"""
        return DatabaseException(message, code, detail)
    
    @staticmethod
    def wrap_exception(
        exception: Exception,
        message: Optional[str] = None,
    ) -> BaseException:
        """包装未知异常。
        
        如果已经是BaseException则直接返回，否则包装为BaseException。
        """
        if isinstance(exception, BaseException):
            return exception
        
        return BaseException(
            message=message or f"系统内部错误: {str(exception)}",
            code=ErrorCode.UNKNOWN_ERROR,
            status_code=500,
            detail=str(exception),
        )
