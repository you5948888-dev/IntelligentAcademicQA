"""数据库工厂模块。

提供统一的数据库管理功能：
- 数据库连接管理
- ORM会话管理
- 数据库初始化
"""

from typing import Optional
from contextlib import contextmanager

from sqlalchemy import create_engine, Engine
from sqlalchemy.orm import sessionmaker, Session, declarative_base

from .config import get_config
from .logger import get_logger

logger = get_logger(__name__)

# SQLAlchemy Base
Base = declarative_base()


class DatabaseFactory:
    """数据库工厂类。
    
    使用示例：
        # 初始化数据库
        DatabaseFactory.initialize("sqlite:///data/app.db")
        
        # 获取会话
        with DatabaseFactory.get_session() as session:
            session.add(user)
            session.commit()
    """
    
    _engine: Optional[Engine] = None
    _session_factory: Optional[sessionmaker] = None
    _initialized: bool = False
    
    @classmethod
    def initialize(
        cls,
        database_url: Optional[str] = None,
        echo: bool = False,
        pool_size: int = 5,
        max_overflow: int = 10,
    ) -> None:
        """初始化数据库连接。
        
        Args:
            database_url: 数据库连接URL，例如 sqlite:///data/app.db
            echo: 是否打印SQL语句
            pool_size: 连接池大小
            max_overflow: 连接池溢出大小
        """
        if cls._initialized:
            return
        
        # 从配置获取数据库URL
        if database_url is None:
            database_url = get_config("database.url", "sqlite:///data/app.db")
        
        # 创建引擎
        if database_url.startswith("sqlite"):
            # SQLite不需要连接池
            cls._engine = create_engine(
                database_url,
                echo=echo,
                connect_args={"check_same_thread": False},
            )
        else:
            cls._engine = create_engine(
                database_url,
                echo=echo,
                pool_size=pool_size,
                max_overflow=max_overflow,
            )
        
        # 创建会话工厂
        cls._session_factory = sessionmaker(
            bind=cls._engine,
            autocommit=False,
            autoflush=False,
        )
        
        cls._initialized = True
        logger.info(f"数据库初始化完成: {database_url}")
    
    @classmethod
    def create_tables(cls) -> None:
        """创建所有表。"""
        if cls._engine is None:
            raise RuntimeError("数据库未初始化，请先调用 initialize()")
        
        Base.metadata.create_all(cls._engine)
        logger.info("数据库表创建完成")
    
    @classmethod
    def get_session(cls) -> Session:
        """获取数据库会话。
        
        Returns:
            SQLAlchemy Session实例
        """
        if cls._session_factory is None:
            raise RuntimeError("数据库未初始化，请先调用 initialize()")
        
        return cls._session_factory()
    
    @classmethod
    @contextmanager
    def session_scope(cls):
        """会话上下文管理器。
        
        自动处理提交和回滚。
        
        使用示例：
            with DatabaseFactory.session_scope() as session:
                session.add(user)
                # 自动提交
        """
        session = cls.get_session()
        try:
            yield session
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"数据库操作失败: {e}")
            raise
        finally:
            session.close()
    
    @classmethod
    def get_engine(cls) -> Engine:
        """获取数据库引擎。"""
        if cls._engine is None:
            raise RuntimeError("数据库未初始化，请先调用 initialize()")
        return cls._engine
    
    @classmethod
    def close(cls) -> None:
        """关闭数据库连接。"""
        if cls._engine:
            cls._engine.dispose()
            cls._engine = None
            cls._session_factory = None
            cls._initialized = False
            logger.info("数据库连接已关闭")


# 便捷函数
def get_db_session():
    """获取数据库会话的便捷函数。"""
    return DatabaseFactory.get_session()


def init_database(database_url: Optional[str] = None) -> None:
    """初始化数据库的便捷函数。"""
    DatabaseFactory.initialize(database_url)
