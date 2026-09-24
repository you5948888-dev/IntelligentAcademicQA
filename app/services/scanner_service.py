"""知识库自动扫描服务。

实现顶级项目的做法：
- 自动扫描目录
- 增量更新
- 元数据自动识别
"""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Set

from ..core import get_logger
from ..core.database import DatabaseFactory
from ..models import Document

logger = get_logger(__name__)


class KnowledgeBaseScanner:
    """知识库扫描器

    扫描知识库目录，把还没登记过的文件登记到文档表（幂等，不复制文件、
    不做向量化）。向量索引由 `POST /api/knowledge-base/reindex` 统一重建，
    这样应用启动不会被 embedding 阻塞。

    使用示例：
        scanner = KnowledgeBaseScanner()

        # 扫描并登记
        result = scanner.scan_and_index()

        # 只扫描新文件
        result = scanner.scan_incremental()
    """

    # 支持的文件类型
    SUPPORTED_EXTENSIONS = {".pdf", ".doc", ".docx", ".txt", ".md", ".markdown"}

    # 扫描状态文件
    STATE_FILE = "data/.scan_state.json"

    def __init__(
        self,
        scan_dir: str = "knowledge_base",
        auto_index: bool = True,
    ):
        """初始化扫描器

        Args:
            scan_dir: 扫描目录
            auto_index: 是否自动登记新发现的文件
        """
        self.scan_dir = Path(scan_dir)
        self.auto_index = auto_index
        self.logger = get_logger("scanner")

        # 加载扫描状态
        self.state = self._load_state()

    def scan_and_index(self) -> Dict[str, Any]:
        """扫描并登记所有未登记的文件

        Returns:
            扫描结果
        """
        self.logger.info(f"开始扫描目录: {self.scan_dir}")

        # 1. 扫描文件
        files = self._scan_files()
        self.logger.info(f"发现 {len(files)} 个文件")

        # 2. 获取已登记文件
        registered_paths = self._get_registered_paths()
        self.logger.info(f"已登记 {len(registered_paths)} 个文件")

        # 3. 找出新文件
        new_files = [f for f in files if f["key"] not in registered_paths]
        self.logger.info(f"新增 {len(new_files)} 个文件")

        # 4. 登记新文件
        results = {
            "total_files": len(files),
            "indexed_files": len(registered_paths),
            "new_files": len(new_files),
            "success": 0,
            "failed": 0,
            "skipped": len(files) - len(new_files),
        }

        if new_files and self.auto_index:
            for file_info in new_files:
                try:
                    self._index_file(file_info)
                    results["success"] += 1
                except Exception as e:
                    self.logger.error(f"登记失败 {file_info['name']}: {e}")
                    results["failed"] += 1

            # 更新扫描状态
            self._save_state(files)

        self.logger.info(f"扫描完成: {results}")
        return results

    def scan_incremental(self) -> Dict[str, Any]:
        """增量扫描（只处理新文件）"""
        return self.scan_and_index()

    def _scan_files(self) -> List[Dict[str, Any]]:
        """扫描目录中的文件"""
        files = []

        if not self.scan_dir.exists():
            self.logger.warning(f"目录不存在: {self.scan_dir}")
            return files

        for file_path in self.scan_dir.rglob("*"):
            # 跳过目录
            if not file_path.is_file():
                continue

            # 跳过隐藏文件和内部文件
            if file_path.name.startswith(".") or file_path.name.startswith("_"):
                continue

            # 检查文件类型
            if file_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
                continue

            # 计算文件哈希
            file_hash = self._calculate_hash(file_path)

            # 提取元数据
            metadata = self._extract_metadata(file_path)

            files.append(
                {
                    "key": str(file_path.resolve()),
                    "path": str(file_path),
                    "name": file_path.name,
                    "size": file_path.stat().st_size,
                    "hash": file_hash,
                    "metadata": metadata,
                }
            )

        return files

    def _calculate_hash(self, file_path: Path) -> str:
        """计算文件哈希（用于检测内容变化）"""
        hasher = hashlib.md5()

        # 使用文件路径+大小+修改时间作为哈希
        stat = file_path.stat()
        hash_input = f"{file_path.resolve()}:{stat.st_size}:{stat.st_mtime}"
        hasher.update(hash_input.encode())

        return hasher.hexdigest()

    def _extract_metadata(self, file_path: Path) -> Dict[str, Any]:
        """从文件路径提取元数据"""
        metadata = {
            "doc_type": "other",
            "student_level": "all",
            "college": None,
            "major": None,
        }

        path_str = str(file_path)
        name = file_path.name

        # 1. 文档类型（从目录或文件名推断）
        type_mapping = {
            "培养方案": "training_plan",
            "培养计划": "training_plan",
            "学生手册": "student_handbook",
            "手册": "student_handbook",
            "课程大纲": "course_outline",
            "教学大纲": "course_outline",
            "通知": "notice",
            "公告": "notice",
            "政策": "policy",
            "规定": "policy",
        }

        for keyword, doc_type in type_mapping.items():
            if keyword in path_str or keyword in name:
                metadata["doc_type"] = doc_type
                break

        # 2. 学生层次
        level_mapping = {
            "本科": "undergraduate",
            "本科生": "undergraduate",
            "研究生": "graduate",
            "硕士": "graduate",
            "博士": "doctoral",
        }

        for keyword, level in level_mapping.items():
            if keyword in path_str or keyword in name:
                metadata["student_level"] = level
                break

        # 3. 学院
        colleges = [
            "计算机学院",
            "水利学院",
            "电气工程学院",
            "土木与交通学院",
            "机械学院",
            "环境与市政工程学院",
            "管理与经济学院",
            "数学与统计学院",
            "外国语学院",
            "法学院",
            "艺术学院",
        ]

        for college in colleges:
            if college in path_str or college in name:
                metadata["college"] = college
                break

        return metadata

    def _get_registered_paths(self) -> Set[str]:
        """获取已登记文件的绝对路径集合（数据库 + 扫描状态）。"""
        registered: Set[str] = set()

        try:
            with DatabaseFactory.session_scope() as session:
                registered.update(
                    str(Path(doc.file_path).resolve())
                    for doc in session.query(Document).all()
                    if doc.file_path
                )
        except Exception:
            pass

        # 合并上次扫描记录（路径而非哈希，路径稳定、哈希随 mtime 变化）
        try:
            state_path = Path(self.STATE_FILE)
            if state_path.exists():
                with open(state_path) as f:
                    state = json.load(f)
                raw_files = state.get("files") or []
                if isinstance(raw_files, (list, tuple)):
                    registered.update(str(Path(path).resolve()) for path in raw_files)
        except Exception:
            pass

        return registered

    def _index_file(self, file_info: Dict[str, Any]) -> None:
        """登记单个文件为「待索引」。

        这里刻意不复制文件、不估算 chunk_count：知识库目录里的原始文件就是索引
        来源，切块数只有真正向量化之后才知道，编造的数字只会让统计页失真。
        """
        file_path = Path(file_info["path"])
        metadata = file_info.get("metadata") or {}

        with DatabaseFactory.session_scope() as session:
            document = Document(
                filename=file_info["name"],
                original_filename=file_info["name"],
                file_path=str(file_path),
                file_size=file_info["size"],
                file_type=file_path.suffix.lower(),
                doc_type=metadata.get("doc_type"),
                student_level=metadata.get("student_level"),
                college=metadata.get("college"),
                major=metadata.get("major"),
                chunk_count=0,
                status="pending",
            )
            session.add(document)

        self.logger.info(f"登记待索引文档: {file_info['name']}")

    def _load_state(self) -> Dict[str, Any]:
        """加载扫描状态"""
        state_path = Path(self.STATE_FILE)
        if state_path.exists():
            with open(state_path) as f:
                return json.load(f)
        return {"last_scan": None, "files": []}

    def _save_state(self, files: List[Dict[str, Any]]) -> None:
        """保存扫描状态"""
        state_path = Path(self.STATE_FILE)
        state_path.parent.mkdir(parents=True, exist_ok=True)

        state = {
            "last_scan": datetime.now().isoformat(),
            "files": [f["path"] for f in files],
        }

        self.state = state
        with open(state_path, "w") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)

    def get_scan_status(self) -> Dict[str, Any]:
        """获取扫描状态"""
        return {
            "scan_dir": str(self.scan_dir),
            "last_scan": self.state.get("last_scan"),
            "total_files": len(self.state.get("files") or []),
        }


# 全局实例
_scanner: KnowledgeBaseScanner | None = None


def get_scanner() -> KnowledgeBaseScanner:
    """获取扫描器实例"""
    global _scanner
    if _scanner is None:
        _scanner = KnowledgeBaseScanner()
    return _scanner


def scan_knowledge_base() -> Dict[str, Any]:
    """扫描知识库"""
    return get_scanner().scan_and_index()
