"""用户认证模块。

提供用户认证功能：
- JWT Token认证
- 密码加密
- 用户验证
"""

from datetime import datetime, timedelta
from typing import Optional, Dict, Any

from jose import JWTError, jwt
from passlib.context import CryptContext
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from ..core import get_logger, get_config
from ..core.database import DatabaseFactory
from ..models import User

logger = get_logger(__name__)

# 密码加密上下文
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# HTTP Bearer认证
security = HTTPBearer(auto_error=False)


class AuthService:
    """认证服务。"""
    
    @staticmethod
    def get_secret_key() -> str:
        """获取JWT密钥。"""
        return get_config("auth.secret_key", "your-secret-key-change-in-production")
    
    @staticmethod
    def get_algorithm() -> str:
        """获取JWT算法。"""
        return get_config("auth.algorithm", "HS256")
    
    @staticmethod
    def get_expire_minutes() -> int:
        """获取Token过期时间（分钟）。"""
        return get_config("auth.expire_minutes", 60)
    
    @staticmethod
    def hash_password(password: str) -> str:
        """加密密码。
        
        Args:
            password: 原始密码
            
        Returns:
            加密后的密码
        """
        return pwd_context.hash(password)
    
    @staticmethod
    def verify_password(plain_password: str, hashed_password: str) -> bool:
        """验证密码。
        
        Args:
            plain_password: 原始密码
            hashed_password: 加密后的密码
            
        Returns:
            是否匹配
        """
        return pwd_context.verify(plain_password, hashed_password)
    
    @staticmethod
    def create_access_token(
        data: Dict[str, Any],
        expires_delta: Optional[timedelta] = None
    ) -> str:
        """创建访问Token。
        
        Args:
            data: Token数据
            expires_delta: 过期时间增量
            
        Returns:
            JWT Token
        """
        to_encode = data.copy()
        
        if expires_delta:
            expire = datetime.utcnow() + expires_delta
        else:
            expire = datetime.utcnow() + timedelta(
                minutes=AuthService.get_expire_minutes()
            )
        
        to_encode.update({"exp": expire})
        
        encoded_jwt = jwt.encode(
            to_encode,
            AuthService.get_secret_key(),
            algorithm=AuthService.get_algorithm()
        )
        
        return encoded_jwt
    
    @staticmethod
    def decode_token(token: str) -> Optional[Dict[str, Any]]:
        """解码Token。
        
        Args:
            token: JWT Token
            
        Returns:
            Token数据或None
        """
        try:
            payload = jwt.decode(
                token,
                AuthService.get_secret_key(),
                algorithms=[AuthService.get_algorithm()]
            )
            return payload
        except JWTError as e:
            logger.warning(f"Token解码失败: {e}")
            return None
    
    @staticmethod
    def authenticate_user(username: str, password: str) -> Optional[User]:
        """验证用户。
        
        Args:
            username: 用户名
            password: 密码
            
        Returns:
            用户对象或None
        """
        try:
            with DatabaseFactory.session_scope() as session:
                user = session.query(User).filter(
                    User.username == username,
                    User.is_active == True
                ).first()
                
                if user is None:
                    return None
                
                if not user.hashed_password:
                    return None
                
                if not AuthService.verify_password(password, user.hashed_password):
                    return None
                
                return user
        except Exception as e:
            logger.error(f"用户验证失败: {e}")
            return None
    
    @staticmethod
    def register_user(
        username: str,
        password: str,
        email: Optional[str] = None,
        nickname: Optional[str] = None,
    ) -> Optional[User]:
        """注册用户。
        
        Args:
            username: 用户名
            password: 密码
            email: 邮箱
            nickname: 昵称
            
        Returns:
            用户对象或None
        """
        try:
            with DatabaseFactory.session_scope() as session:
                # 检查用户名是否已存在
                existing = session.query(User).filter(
                    User.username == username
                ).first()
                
                if existing:
                    return None
                
                # 创建用户
                user = User(
                    username=username,
                    hashed_password=AuthService.hash_password(password),
                    email=email,
                    nickname=nickname or username,
                    is_active=True,
                )
                session.add(user)
                session.flush()
                
                return user
        except Exception as e:
            logger.error(f"用户注册失败: {e}")
            return None


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)
) -> Optional[Dict[str, Any]]:
    """获取当前用户（依赖注入）。
    
    Args:
        credentials: HTTP认证凭据
        
    Returns:
        用户信息或None
    """
    if credentials is None:
        return None
    
    token = credentials.credentials
    payload = AuthService.decode_token(token)
    
    if payload is None:
        return None
    
    username = payload.get("sub")
    if username is None:
        return None
    
    return {
        "username": username,
        "user_id": payload.get("user_id"),
        "is_admin": payload.get("is_admin", False),
    }


async def require_auth(
    user: Optional[Dict[str, Any]] = Depends(get_current_user)
) -> Dict[str, Any]:
    """要求认证（依赖注入）。
    
    Args:
        user: 用户信息
        
    Returns:
        用户信息
        
    Raises:
        HTTPException: 未认证时抛出401
    """
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="未认证",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


async def require_admin(
    user: Dict[str, Any] = Depends(require_auth)
) -> Dict[str, Any]:
    """要求管理员权限（依赖注入）。
    
    Args:
        user: 用户信息
        
    Returns:
        用户信息
        
    Raises:
        HTTPException: 非管理员时抛出403
    """
    if not user.get("is_admin", False):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="需要管理员权限",
        )
    return user
