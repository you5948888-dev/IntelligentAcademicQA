from pathlib import Path

import pdfplumber
from fastapi import HTTPException

from indexing import KNOWLEDGE_BASE_DIR, load_single_document


def ensure_safe_source_path(path_text: str) -> Path:
    resolved = Path(path_text).resolve()
    kb_root = KNOWLEDGE_BASE_DIR.resolve()
    if kb_root not in resolved.parents and resolved != kb_root:
        raise HTTPException(status_code=400, detail="仅允许查看知识库中的文件")
    if not resolved.exists():
        raise HTTPException(status_code=404, detail="原文文件不存在")
    return resolved


def load_source_preview(path: Path, page: int | None) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        with pdfplumber.open(str(path)) as pdf:
            if not pdf.pages:
                return "该PDF暂无可读取内容。"
            target_index = max(0, min((page or 1) - 1, len(pdf.pages) - 1))
            content = pdf.pages[target_index].extract_text() or ""
            return content.strip() or "该页未提取到可读文本。"

    if suffix in {".txt", ".md", ".markdown"}:
        return path.read_text(encoding="utf-8", errors="ignore")[:6000] or "该文件暂无可读取内容。"

    documents = load_single_document(path)
    if not documents:
        return "该文件暂无可读取内容。"

    if page is not None:
        same_page = [
            doc.page_content
            for doc in documents
            if int(doc.metadata.get("page", 0) or 0) == int(page)
        ]
        if same_page:
            return "\n".join(same_page)[:6000]

    return "\n".join(doc.page_content for doc in documents[:6])[:6000]


def load_source_preview_payload(
    file_path: str, page: int | None, source_file: str | None = None
) -> dict:
    safe_path = ensure_safe_source_path(file_path)
    content = load_source_preview(safe_path, page)
    return {
        "status": "success",
        "source_file": source_file or safe_path.name,
        "file_path": str(safe_path),
        "page": page,
        "content": content,
    }
