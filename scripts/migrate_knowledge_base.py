"""知识库迁移脚本。

将旧的目录结构迁移到新的扁平化存储。
"""

import os
import shutil
from pathlib import Path
from datetime import datetime


def migrate_knowledge_base():
    """迁移知识库"""
    
    old_base = Path("knowledge_base")
    new_base = Path("knowledge_base/files")
    
    # 创建新目录
    new_base.mkdir(parents=True, exist_ok=True)
    
    # 支持的文件扩展名
    supported = [".pdf", ".doc", ".docx", ".txt", ".md"]
    
    migrated = 0
    skipped = 0
    
    # 遍历旧目录
    for file_path in old_base.rglob("*"):
        # 跳过新目录
        if "files" in file_path.parts:
            continue
        
        # 只处理文件
        if not file_path.is_file():
            continue
        
        # 检查文件类型
        if file_path.suffix.lower() not in supported:
            skipped += 1
            continue
        
        # 生成新文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        random_hex = os.urandom(4).hex()
        new_name = f"{timestamp}_{random_hex}{file_path.suffix}"
        new_path = new_base / new_name
        
        # 复制文件
        try:
            shutil.copy2(file_path, new_path)
            print(f"迁移: {file_path.name} -> {new_name}")
            migrated += 1
        except Exception as e:
            print(f"失败: {file_path.name} - {e}")
    
    print(f"\n迁移完成: {migrated} 个文件, 跳过: {skipped} 个")
    print(f"新目录: {new_base}")


if __name__ == "__main__":
    migrate_knowledge_base()
