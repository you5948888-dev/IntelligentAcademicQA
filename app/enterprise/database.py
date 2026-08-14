"""企业级数据库模块。

支持：
- PostgreSQL读写分离
- 连接池管理
- 数据库迁移
- 慢查询监控
"""

import time
from typing import Optional, Dict, Any, List
from contextlib import contextmanager
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import QueuePool

from ..core import get_logger, get_config

logger = get_logger(__name__)


class DatabaseManager:
    """数据库管理器。
    
    支持读写分离和连接池管理。
    """
    
    _instance: Optional["DatabaseManager"] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if hasattr(self, '_initialized'):
            return
        
        self._initialized = True
        self.write_engine = None
        self.read_engine = None
        self.write_session_factory = None
        self.read_session_factory = None
        self.logger = get_logger("database")
        
        # 慢查询阈值（秒）
        self.slow_query_threshold = 1.0
        
        # 统计
        self.stats = {
            "total_queries": 0,
            "slow_queries": 0,
            "errors": 0,
        }
    
    def initialize(
        self,
        write_url: str,
        read_url: Optional[str] = None,
        pool_size: int = 20,
        max_overflow: int = 30,
        pool_timeout: int = 30,
        pool_recycle: int = 1800,
    ) -> None:
        """初始化数据库连接。
        
        Args:
            write_url: 写库连接URL
            read_url: 读库连接URL（可选，默认使用写库）
            pool_size: 连接池大小
            max_overflow: 最大溢出连接数
            pool_timeout: 连接超时
            pool_recycle: 连接回收时间
        """
        self.logger.info(f"初始化数据库: write={write_url[:50]}...")
        
        # 创建写库引擎
        self.write_engine = create_engine(
            write_url,
            poolclass=QueuePool,
            pool_size=pool_size,
            max_overflow=max_overflow,
            pool_timeout=pool_timeout,
            pool_recycle=pool_recycle,
            pool_pre_ping=True,
            echo=False,
        )
        
        # 创建读库引擎
        read_url = read_url or write_url
        self.read_engine = create_engine(
            read_url,
            poolclass=QueuePool,
            pool_size=pool_size,
            max_overflow=max_overflow,
            pool_timeout=pool_timeout,
            pool_recycle=pool_recycle,
            pool_pre_ping=True,
            echo=False,
        )
        
        # 创建会话工厂
        self.write_session_factory = sessionmaker(bind=self.write_engine)
        self.read_session_factory = sessionmaker(bind=self.read_engine)
        
        # 注册事件监听
        self._register_events(self.write_engine)
        self._register_events(self.read_engine)
        
        self.logger.info("数据库初始化完成")
    
    def _register_events(self, engine) -> None:
        """注册数据库事件。"""
        @event.listens_for(engine, "before_cursor_execute")
        def before_cursor_execute(conn, cursor, statement, parameters, context, executemany):
            conn.info.setdefault("query_start_time", []).append(time.time())
        
        @event.listens_for(engine, "after_cursor_execute")
        def after_cursor_execute(conn, cursor, statement, parameters, context, executemany):
            total = time.time() - conn.info["query_start_time"].pop(-1)
            self.stats["total_queries"] += 1
            
            if total > self.slow_query_threshold:
                self.stats["slow_queries"] += 1
                self.logger.warning(f"慢查询 ({total:.3f}s): {statement[:200]}")
    
    @contextmanager
    def write_session(self):
        """获取写会话。"""
        session = self.write_session_factory()
        try:
            yield session
            session.commit()
        except Exception as e:
            session.rollback()
            self.stats["errors"] += 1
            self.logger.error(f"数据库写操作失败: {e}")
            raise
        finally:
            session.close()
    
    @contextmanager
    def read_session(self):
        """获取读会话。"""
        session = self.read_session_factory()
        try:
            yield session
        except Exception as e:
            self.stats["errors"] += 1
            self.logger.error(f"数据库读操作失败: {e}")
            raise
        finally:
            session.close()
    
    def get_session(self, read_only: bool = False) -> Session:
        """获取会话。"""
        if read_only:
            return self.read_session_factory()
        return self.write_session_factory()
    
    def health_check(self) -> Dict[str, Any]:
        """健康检查。"""
        result = {
            "write_db": "unknown",
            "read_db": "unknown",
            "stats": self.stats,
        }
        
        try:
            with self.write_engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            result["write_db"] = "healthy"
        except Exception as e:
            result["write_db"] = f"unhealthy: {e}"
        
        try:
            with self.read_engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            result["read_db"] = "healthy"
        except Exception as e:
            result["read_db"] = f"unhealthy: {e}"
        
        return result
    
    def close(self) -> None:
        """关闭连接。"""
        if self.write_engine:
            self.write_engine.dispose()
        if self.read_engine:
            self.read_engine.dispose()
        self.logger.info("数据库连接已关闭")


# 全局实例
db_manager = DatabaseManager()


# 便捷函数
def get_write_session():
    """获取写会话。"""
    return db_manager.write_session()


def get_read_session():
    """获取读会话。"""
    return db_manager.read_session()
