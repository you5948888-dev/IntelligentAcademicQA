"""知识库构建与文档入库。

答辩定位：
- 文档来源：`knowledge_base/` 和 `knowledge_base/uploads/`。
- 文档解析：PDF 走 `rag/table_extractor.py`，其他格式走 LangChain Loader。
- 文档切块：表格单独保留，普通文本按长度和中文标点切分。
- 向量库：使用本地 BGE embedding 写入 Chroma `vectorstore/`。
"""

import json
import logging
import re
import shutil
import uuid
from pathlib import Path
from typing import Callable, Iterable

import torch
from langchain_chroma import Chroma
from langchain_community.document_loaders import (
    TextLoader,
    UnstructuredExcelLoader,
    UnstructuredMarkdownLoader,
    UnstructuredWordDocumentLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from rag.table_extractor import load_pdf_with_tables

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
# 目录说明：
# - knowledge_base：系统原始知识库，按学院/通用/上传等目录组织。
# - vectorstore：Chroma 持久化目录，保存切块后的向量索引。
# - bge-base-zh-v1.5：本地 embedding 模型，负责把文本变成向量。
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base"
UPLOAD_DIR = KNOWLEDGE_BASE_DIR / "uploads"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
EMBEDDING_MODEL_DIR = BASE_DIR / "bge-base-zh-v1.5"
CONVERTED_DOC_CACHE_DIR = BASE_DIR / ".cache" / "converted_docs"

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".md",
    ".markdown",
    ".doc",
    ".docx",
    ".xls",
    ".xlsx",
}


def ensure_directories() -> None:
    """创建知识库、上传目录和向量库目录。"""

    KNOWLEDGE_BASE_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)


def convert_legacy_doc_to_docx(file_path: Path) -> Path | None:
    """将旧版 `.doc` 转为 `.docx`，避免解析器不支持老 Word 格式。"""

    if file_path.suffix.lower() != ".doc":
        return None

    try:
        stamp = f"{file_path.stat().st_size}_{int(file_path.stat().st_mtime)}"
    except OSError:
        stamp = uuid.uuid4().hex

    CONVERTED_DOC_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    converted_path = CONVERTED_DOC_CACHE_DIR / f"{file_path.stem}__{stamp}.docx"
    try:
        if converted_path.exists() and converted_path.stat().st_mtime >= file_path.stat().st_mtime:
            return converted_path
    except OSError:
        pass

    pythoncom = None
    word = None
    doc = None
    try:
        try:
            import pythoncom as pythoncom_module

            pythoncom = pythoncom_module
            pythoncom.CoInitialize()
        except Exception:
            pythoncom = None

        import win32com.client

        word = win32com.client.DispatchEx("Word.Application")
        word.Visible = False
        word.DisplayAlerts = 0
        doc = word.Documents.Open(str(file_path), False, True)
        doc.SaveAs2(str(converted_path), 16)
        return converted_path
    except Exception as exc:
        print(f"[DOC转换失败] {file_path}: {exc}")
        return None
    finally:
        if doc is not None:
            try:
                doc.Close(False)
            except Exception:
                pass
        if word is not None:
            try:
                word.Quit()
            except Exception:
                pass
        if pythoncom is not None:
            try:
                pythoncom.CoUninitialize()
            except Exception:
                pass


def get_embedding_model():
    """加载本地向量模型；优先使用新版 langchain_huggingface，失败时兼容旧接口。"""

    model_kwargs = {"device": "cuda" if torch.cuda.is_available() else "cpu"}
    encode_kwargs = {"normalize_embeddings": True}

    try:
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=str(EMBEDDING_MODEL_DIR),
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs,
        )
    except ImportError:
        from langchain_community.embeddings import HuggingFaceBgeEmbeddings

        return HuggingFaceBgeEmbeddings(
            model_name=str(EMBEDDING_MODEL_DIR),
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs,
            query_instruction="为这个句子生成表示以用于检索相关文章：",
        )


def infer_document_scope(file_path: Path) -> dict:
    """根据文件夹归属生成检索元数据，用于后续按专业/手册/上传文件过滤。

    `major` 统一取「真实专业名」（如 `人工智能`），与 documents 表、知识图谱、
    检索过滤表保持同一口径；只有推断不出专业时（学生手册/课程大纲等）才退回
    文件名主体作为展示用标题。
    """

    from app.services.metadata_service import extract_major

    parent_name = file_path.parent.name
    suffix = file_path.suffix.lower()
    # 培养方案类文件名能可靠推出真实专业，其余文档（手册/大纲/通知）没有专业归属，
    # 保留文件名主体，仅用于来源展示，不会被任何专业过滤命中。
    major_name = extract_major(file_path.name) or file_path.stem

    if parent_name == "common":
        college_name = "全校通用"
        category = "handbook"
    elif parent_name == "uploads":
        college_name = "用户上传"
        category = "uploaded"
    else:
        college_name = parent_name
        category = "major"

    return {
        "college": college_name,
        "major": major_name,
        "source_file": file_path.name,
        "file_path": str(file_path),
        "file_ext": suffix,
        "source_category": category,
    }


def normalize_metadata(metadata: dict) -> dict:
    """把复杂元数据转成 Chroma 支持的简单类型。

    答辩说法：每个切块都携带学院、专业、文件名、页码等元数据，后续才能做范围过滤和溯源。
    """

    normalized = {}
    allowed_types = (str, int, float, bool)

    for key, value in metadata.items():
        if isinstance(value, allowed_types):
            normalized[key] = value
            continue

        try:
            normalized[key] = json.dumps(value, ensure_ascii=False)
        except TypeError:
            normalized[key] = str(value)

    return normalized


def load_via_langchain_loader(file_path: Path) -> list[Document]:
    """非 PDF 文件的统一解析入口。

    txt/md/Word/Excel 走 LangChain 的 loader；PDF 因为表格多，单独交给 table_extractor。
    """

    suffix = file_path.suffix.lower()

    if suffix == ".txt":
        loader = TextLoader(str(file_path), autodetect_encoding=True)
    elif suffix in {".md", ".markdown"}:
        loader = UnstructuredMarkdownLoader(str(file_path), mode="elements")
    elif suffix == ".doc":
        loader_path = convert_legacy_doc_to_docx(file_path) or file_path
        loader = UnstructuredWordDocumentLoader(str(loader_path), mode="elements")
    elif suffix == ".docx":
        loader = UnstructuredWordDocumentLoader(str(file_path), mode="elements")
    elif suffix in {".xls", ".xlsx"}:
        loader = UnstructuredExcelLoader(str(file_path), mode="elements")
    else:
        raise ValueError(f"不支持的文档类型: {suffix}")

    return loader.load()


def enrich_documents(documents: Iterable[Document], base_metadata: dict) -> list[Document]:
    """给每个 Document 补充稳定元数据。

    讲解重点：`doc_id` 区分片段，`chunk_source_index` 记录原始顺序，`file_path` 用于点击溯源。
    """

    enriched = []

    for index, document in enumerate(documents):
        metadata = {
            **base_metadata,
            **document.metadata,
            "doc_id": str(uuid.uuid4()),
            "chunk_source_index": index,
        }
        document.metadata = normalize_metadata(metadata)
        enriched.append(document)

    return enriched


def load_single_document(
    file_path: str | Path, extra_metadata: dict | None = None
) -> list[Document]:
    """解析单个文件并补齐元数据，是上传入库和全量入库共用的入口。

    `extra_metadata` 用于覆盖目录推断出的元数据：管理后台上传时用户显式选择的
    学院/专业/文档类型必须优先于「按所在文件夹猜」，否则检索过滤会命中错误的范围。
    """

    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"暂不支持 {suffix} 文件")

    base_metadata = infer_document_scope(path)
    if extra_metadata:
        # 只接受非空值，避免把 None/"" 覆盖掉已推断出的有效元数据。
        base_metadata.update(
            {key: value for key, value in extra_metadata.items() if value not in (None, "")}
        )

    if suffix == ".pdf":
        documents = load_pdf_with_tables(
            file_path=str(path),
            college=base_metadata["college"],
            major=base_metadata["major"],
            source_file=base_metadata["source_file"],
        )
    else:
        documents = load_via_langchain_loader(path)
        for document in documents:
            document.metadata = {
                **document.metadata,
                "doc_type": "text",
            }

    return enrich_documents(documents, base_metadata)


def load_documents(base_path: str | Path = KNOWLEDGE_BASE_DIR) -> list[Document]:
    """扫描知识库目录，加载所有支持格式的文件。

    答辩时如果老师问“知识库文件放哪”，就看这里的 `base_path=KNOWLEDGE_BASE_DIR`。
    """

    all_documents: list[Document] = []
    base_dir = Path(base_path)

    for file_path in sorted(base_dir.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        try:
            documents = load_single_document(file_path)
            all_documents.extend(documents)
            print(f"[加载完成] {file_path.name} -> {len(documents)} 个文档片段")
        except Exception as exc:
            print(f"[加载失败] {file_path}: {exc}")

    return all_documents


def clean_text(text: str) -> str:
    """清洗文本噪声：去掉空字符、中文中间多余空格和重复空行。"""

    text = text.replace("\x00", " ")
    text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def clean_documents(documents: Iterable[Document]) -> list[Document]:
    """过滤过短片段，并保证入库前内容和元数据都是干净的。"""

    cleaned: list[Document] = []

    for document in documents:
        content = clean_text(document.page_content)
        if len(content) < 15:
            continue

        document.page_content = content
        document.metadata = normalize_metadata(document.metadata)
        cleaned.append(document)

    return cleaned


def split_markdown_document(document: Document) -> list[Document]:
    """Markdown 先按标题结构切，再按长度切，尽量保留章节语义。"""

    headers = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ]
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers)
    header_docs = splitter.split_text(document.page_content)
    chunks: list[Document] = []

    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n## ", "\n### ", "\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        chunk_size=700,
        chunk_overlap=120,
    )

    for part in header_docs or [Document(page_content=document.page_content, metadata={})]:
        merged = Document(
            page_content=part.page_content,
            metadata={**document.metadata, **part.metadata},
        )
        chunks.extend(text_splitter.split_documents([merged]))

    return chunks


def split_documents(documents: Iterable[Document]) -> list[Document]:
    """把原始文档拆成适合向量检索的片段；表格片段会被优先保留。"""

    table_docs: list[Document] = []
    text_docs: list[Document] = []

    for document in documents:
        if document.metadata.get("doc_type") == "table":
            # 表格通常包含学分、学时、占比等关键数值，单独保留并加标记，检索时更容易被加权命中。
            document.page_content = "【结构化表格】\n" + document.page_content
            table_docs.append(document)
        elif str(document.metadata.get("file_ext", "")).lower() in {".md", ".markdown"}:
            text_docs.extend(split_markdown_document(document))
        else:
            text_docs.append(document)

    splitter = RecursiveCharacterTextSplitter(
        # 中文标点放进 separators，避免把一句中文硬切断，回答时上下文更完整。
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        chunk_size=600,
        chunk_overlap=120,
    )

    split_text_docs: list[Document] = []
    normal_docs = [
        doc for doc in text_docs if doc.metadata.get("file_ext") not in {".md", ".markdown"}
    ]
    markdown_docs = [
        doc for doc in text_docs if doc.metadata.get("file_ext") in {".md", ".markdown"}
    ]

    if normal_docs:
        split_text_docs.extend(splitter.split_documents(normal_docs))
    split_text_docs.extend(markdown_docs)

    for chunk_index, document in enumerate(table_docs + split_text_docs):
        document.metadata["chunk_index"] = chunk_index

    print(
        f"[切块完成] 表格块 {len(table_docs)} 个, 文本块 {len(split_text_docs)} 个, 总计 {len(table_docs) + len(split_text_docs)} 个"
    )
    return table_docs + split_text_docs


def get_vectorstore() -> Chroma:
    """获取当前 Chroma 向量库对象，检索和增量入库都会用到。"""

    ensure_directories()
    return Chroma(
        persist_directory=str(VECTORSTORE_DIR),
        embedding_function=get_embedding_model(),
        collection_name="academic_qa",
    )


def rebuild_vectorstore(documents: list[Document] | None = None) -> dict:
    """删除旧 Chroma 数据后全量重建向量库。"""

    ensure_directories()

    if VECTORSTORE_DIR.exists():
        shutil.rmtree(VECTORSTORE_DIR)
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

    if documents is None:
        documents = split_documents(clean_documents(load_documents()))

    Chroma.from_documents(
        documents=documents,
        embedding=get_embedding_model(),
        persist_directory=str(VECTORSTORE_DIR),
        collection_name="academic_qa",
    )

    return {
        "document_count": len(documents),
        "persist_directory": str(VECTORSTORE_DIR),
    }


def add_documents_to_vectorstore(documents: list[Document]) -> dict:
    """增量追加文档到现有 Chroma 向量库。"""

    ensure_directories()
    vectorstore = get_vectorstore()
    vectorstore.add_documents(documents)

    return {
        "document_count": len(documents),
        "persist_directory": str(VECTORSTORE_DIR),
    }


def ingest_uploaded_files(
    files: list[Path],
    extra_metadata: dict | Callable[[Path], dict | None] | None = None,
) -> dict:
    """上传文件的增量入库流程：解析、清洗、切块、追加到向量库。

    `extra_metadata` 既可以是统一字典，也可以是「按文件返回元数据」的函数：
    全量重建索引时需要让每个文件带上自己登记过的学院/专业，避免把用户
    显式选择的元数据覆盖回「按目录猜」的结果。
    """

    raw_documents: list[Document] = []
    loaded_files: list[str] = []
    failed_files: list[str] = []

    for file_path in files:
        try:
            per_file_metadata = (
                extra_metadata(file_path) if callable(extra_metadata) else extra_metadata
            )
            loaded_documents = load_single_document(file_path, extra_metadata=per_file_metadata)
            raw_documents.extend(loaded_documents)
            loaded_files.append(file_path.name)
        except Exception as exc:
            failed_files.append(f"{file_path.name}: {exc}")

    if not raw_documents:
        detail = "；".join(failed_files) if failed_files else "未解析到可入库内容"
        raise ValueError(detail)

    documents = split_documents(clean_documents(raw_documents))
    if not documents:
        detail = "；".join(failed_files) if failed_files else "解析结果为空或文本内容过短"
        raise ValueError(detail)

    stats = add_documents_to_vectorstore(documents)
    stats["uploaded_files"] = loaded_files
    if failed_files:
        stats["failed_files"] = failed_files
    return stats


def remove_documents_by_source(source_file: str) -> int:
    """按来源文件名删除向量库中的全部切块，返回删除条数。

    删除知识库文档时必须同步清理向量，否则被删掉的文档仍会出现在检索结果里。
    向量库不可用时只记录日志并返回 0，避免阻断文档管理操作。
    """

    if not source_file:
        return 0

    try:
        vectorstore = get_vectorstore()
        existing = vectorstore.get(where={"source_file": source_file})
        ids = list(existing.get("ids") or [])
        if not ids:
            return 0
        vectorstore.delete(ids=ids)
        return len(ids)
    except Exception as exc:
        logger.warning(f"删除向量失败（source_file={source_file}）: {exc}")
        return 0


def clear_vectorstore() -> int:
    """清空向量库中的全部切块，返回清理条数。

    刻意不删除 vectorstore 目录：Windows 下 Chroma 仍持有 sqlite 文件句柄时
    `shutil.rmtree` 会报 WinError 32，删除 collection 更稳妥。
    """

    try:
        vectorstore = get_vectorstore()
        ids = list(vectorstore.get(include=[]).get("ids") or [])
        if not ids:
            return 0
        vectorstore.delete(ids=ids)
        return len(ids)
    except Exception as exc:
        logger.warning(f"清空向量库失败: {exc}")
        return 0


def count_chunks_by_source() -> dict[str, int]:
    """统计向量库里每个来源文件的切块数，用于回填管理库的真实 chunk_count。"""

    try:
        vectorstore = get_vectorstore()
        metadatas = vectorstore.get(include=["metadatas"]).get("metadatas") or []
    except Exception as exc:
        logger.warning(f"统计向量库切块失败: {exc}")
        return {}

    counts: dict[str, int] = {}
    for metadata in metadatas:
        source_file = str((metadata or {}).get("source_file") or "")
        if source_file:
            counts[source_file] = counts.get(source_file, 0) + 1
    return counts


if __name__ == "__main__":
    ensure_directories()
    stats = rebuild_vectorstore()
    print(json.dumps(stats, ensure_ascii=False, indent=2))
