"""数据库初始化脚本。

使用方法：
    python scripts/init_db.py
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core import ConfigFactory, LoggerFactory, DatabaseFactory
from app.models import User, Conversation, Message, Document, Feedback

# 初始化日志
LoggerFactory.initialize(log_level="INFO")
logger = LoggerFactory.get_logger(__name__)


def init_database():
    """初始化数据库。"""
    # 加载配置
    config = ConfigFactory.load("config/config.yaml")
    database_url = config.get("database.url", "sqlite:///data/app.db")
    
    # 确保data目录存在
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # 初始化数据库
    DatabaseFactory.initialize(database_url)
    
    # 创建表
    DatabaseFactory.create_tables()
    
    logger.info("数据库初始化完成")
    
    # 创建默认管理员用户（如果不存在）
    create_default_admin()


def create_default_admin():
    """创建默认管理员用户。"""
    try:
        with DatabaseFactory.session_scope() as session:
            # 检查是否已存在管理员
            admin = session.query(User).filter(User.is_admin == True).first()
            if admin is None:
                admin = User(
                    username="admin",
                    nickname="管理员",
                    is_active=True,
                    is_admin=True,
                )
                session.add(admin)
                logger.info("创建默认管理员用户: admin")
            else:
                logger.info(f"管理员用户已存在: {admin.username}")
    except Exception as e:
        logger.error(f"创建管理员用户失败: {e}")


if __name__ == "__main__":
    init_database()
    print("数据库初始化完成！")
