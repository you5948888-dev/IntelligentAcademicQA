"""批量导入脚本。

一键导入knowledge_base目录下的所有文档。
"""

import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core import get_logger
from app.core.database import DatabaseFactory
from app.models import Document

logger = get_logger(__name__)


def batch_import(
    source_dir: str = "knowledge_base",
    target_dir: str = "knowledge_base/files",
):
    """批量导入文档
    
    Args:
        source_dir: 源目录
        target_dir: 目标目录
    """
    source_path = Path(source_dir)
    target_path = Path(target_dir)
    target_path.mkdir(parents=True, exist_ok=True)
    
    # 支持的文件类型
    supported = [".pdf", ".doc", ".docx", ".txt", ".md"]
    
    # 统计
    total = 0
    success = 0
    failed = 0
    skipped = 0
    
    print(f"开始扫描目录: {source_path.absolute()}")
    print(f"目标目录: {target_path.absolute()}")
    print("-" * 50)
    
    # 初始化数据库
    from app.core.database import DatabaseFactory
    from app.core import ConfigFactory
    config = ConfigFactory.load("config/config.yaml")
    database_url = config.get("database.url", "sqlite:///data/app.db")
    DatabaseFactory.initialize(database_url)
    DatabaseFactory.create_tables()
    
    # 扫描文件
    for file_path in source_path.rglob("*"):
        # 跳过目录
        if not file_path.is_file():
            continue
        
        # 跳过files目录（避免重复）
        if "files" in file_path.parts:
            continue
        
        # 检查文件类型
        if file_path.suffix.lower() not in supported:
            skipped += 1
            continue
        
        total += 1
        
        try:
            # 读取文件
            with open(file_path, "rb") as f:
                content = f.read()
            
            # 生成新文件名
            import os
            import uuid
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            random_id = uuid.uuid4().hex[:8]
            new_name = f"{timestamp}_{random_id}{file_path.suffix}"
            new_path = target_path / new_name
            
            # 复制文件
            import shutil
            shutil.copy2(file_path, new_path)
            
            # 自动识别元数据
            metadata = auto_detect_metadata(file_path.name, content)
            
            # 保存到数据库
            with DatabaseFactory.session_scope() as session:
                doc = Document(
                    filename=file_path.name,
                    original_filename=file_path.name,
                    file_path=str(new_path),
                    file_size=len(content),
                    file_type=file_path.suffix,
                    chunk_count=0,
                    status="pending",
                )
                session.add(doc)
                session.flush()
                doc_id = doc.id
            
            # 模拟索引
            with DatabaseFactory.session_scope() as session:
                doc = session.query(Document).filter(Document.id == doc_id).first()
                if doc:
                    doc.status = "completed"
                    doc.chunk_count = estimate_chunks(len(content))
            
            success += 1
            print(f"[OK] {file_path.name} -> {new_name}")
            
        except Exception as e:
            failed += 1
            print(f"[FAIL] {file_path.name}: {e}")
    
    print("-" * 50)
    print(f"导入完成!")
    print(f"  总计: {total}")
    print(f"  成功: {success}")
    print(f"  失败: {failed}")
    print(f"  跳过: {skipped}")


def auto_detect_metadata(filename: str, content: bytes) -> dict:
    """自动识别元数据"""
    metadata = {}
    
    try:
        text = content.decode("utf-8", errors="ignore")[:2000]
    except:
        text = filename
    
    # 文档类型
    type_keywords = {
        "training_plan": ["培养方案", "培养计划"],
        "student_handbook": ["学生手册", "手册"],
        "course_outline": ["课程大纲", "教学大纲"],
        "notice": ["通知", "公告"],
        "policy": ["政策", "规定"],
    }
    
    for doc_type, keywords in type_keywords.items():
        for keyword in keywords:
            if keyword in filename or keyword in text:
                metadata["doc_type"] = doc_type
                break
    
    # 学生层次
    level_keywords = {
        "undergraduate": ["本科", "本科生"],
        "graduate": ["研究生", "硕士"],
        "doctoral": ["博士"],
    }
    
    for level, keywords in level_keywords.items():
        for keyword in keywords:
            if keyword in filename or keyword in text:
                metadata["student_level"] = level
                break
    
    # 学院
    colleges = ["计算机学院", "水利学院", "电气工程学院"]
    for college in colleges:
        if college in filename or college in text:
            metadata["college"] = college
            break
    
    return metadata


def estimate_chunks(file_size: int) -> int:
    """估算切块数量"""
    # 粗略估算：每600字符一个块
    return max(1, file_size // 600)


if __name__ == "__main__":
    from datetime import datetime
    batch_import()
