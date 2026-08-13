"""认证API路由。"""

from typing import Optional
from pydantic import BaseModel, Field

from fastapi import APIRouter, HTTPException, Depends, status

from ..core.auth import AuthService, get_current_user, require_auth
from ..core import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/auth", tags=["用户认证"])


class LoginRequest(BaseModel):
    """登录请求。"""
    username: str = Field(..., min_length=3, max_length=50, description="用户名")
    password: str = Field(..., min_length=6, max_length=100, description="密码")


class RegisterRequest(BaseModel):
    """注册请求。"""
    username: str = Field(..., min_length=3, max_length=50, description="用户名")
    password: str = Field(..., min_length=6, max_length=100, description="密码")
    email: Optional[str] = Field(None, description="邮箱")
    nickname: Optional[str] = Field(None, max_length=50, description="昵称")


class TokenResponse(BaseModel):
    """Token响应。"""
    access_token: str
    token_type: str = "bearer"
    expires_in: int


@router.post("/login", summary="用户登录")
async def login(request: LoginRequest):
    """用户登录，返回JWT Token。"""
    try:
        user = AuthService.authenticate_user(request.username, request.password)
        
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="用户名或密码错误",
            )
        
        # 创建Token
        token = AuthService.create_access_token(
            data={
                "sub": user.username,
                "user_id": user.id,
                "is_admin": user.is_admin,
            }
        )
        
        logger.info(f"用户登录成功: {request.username}")
        
        return {
            "status": "success",
            "data": {
                "access_token": token,
                "token_type": "bearer",
                "expires_in": AuthService.get_expire_minutes() * 60,
                "user": {
                    "id": user.id,
                    "username": user.username,
                    "nickname": user.nickname,
                    "is_admin": user.is_admin,
                }
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"登录失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/register", summary="用户注册")
async def register(request: RegisterRequest):
    """用户注册。"""
    try:
        user = AuthService.register_user(
            username=request.username,
            password=request.password,
            email=request.email,
            nickname=request.nickname,
        )
        
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="用户名已存在",
            )
        
        logger.info(f"用户注册成功: {request.username}")
        
        return {
            "status": "success",
            "data": {
                "id": user.id,
                "username": user.username,
                "nickname": user.nickname,
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"注册失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/me", summary="获取当前用户信息")
async def get_me(user: dict = Depends(require_auth)):
    """获取当前登录用户信息。"""
    return {
        "status": "success",
        "data": user
    }


@router.post("/refresh", summary="刷新Token")
async def refresh_token(user: dict = Depends(require_auth)):
    """刷新Token。"""
    try:
        # 创建新Token
        token = AuthService.create_access_token(
            data={
                "sub": user["username"],
                "user_id": user["user_id"],
                "is_admin": user["is_admin"],
            }
        )
        
        return {
            "status": "success",
            "data": {
                "access_token": token,
                "token_type": "bearer",
                "expires_in": AuthService.get_expire_minutes() * 60,
            }
        }
    except Exception as e:
        logger.error(f"刷新Token失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))
