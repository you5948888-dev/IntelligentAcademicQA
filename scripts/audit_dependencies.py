#!/usr/bin/env python
"""依赖完备性审计工具。

扫描项目源码中实际 `import`/`from ... import` 的第三方包名，
并与 requirements.txt 声明的顶层包比对，找出「代码在导入但依赖清单未声明」的缺口，
避免 CI/全新环境中部署后才发现 ImportError。

用法：
    python scripts/audit_dependencies.py
    python scripts/audit_dependencies.py --fail  # 存在缺口时以非 0 退出（供 CI 使用）
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REQ_FILE = ROOT / "requirements.txt"
SCAN_SUBDIRS = ["app", "retrieval", "services", "scripts", "core"]
SCAN_FILES = [
    "app.py",
    "main.py",
    "indexing.py",
    "table_extractor.py",
    "rag_eval_cache.py",
    "retrieval_cache.py",
    "rag.py",
    "retrieve.py",
    "source_preview_service.py",
    "table_extractor.py",
    "upload_service.py",
]

# 标准库 / 当前项目自己的顶层包，不计入第三方审计。
STDLIB = {
    "abc",
    "argparse",
    "ast",
    "asyncio",
    "base64",
    "bisect",
    "calendar",
    "collections",
    "concurrent",
    "contextlib",
    "contextvars",
    "copy",
    "csv",
    "dataclasses",
    "datetime",
    "enum",
    "functools",
    "glob",
    "gzip",
    "hashlib",
    "hmac",
    "html",
    "http",
    "importlib",
    "inspect",
    "io",
    "itertools",
    "json",
    "logging",
    "math",
    "multiprocessing",
    "numbers",
    "os",
    "pathlib",
    "pickle",
    "pkgutil",
    "platform",
    "queue",
    "random",
    "re",
    "shelve",
    "shutil",
    "signal",
    "site",
    "socket",
    "sqlite3",
    "ssl",
    "statistics",
    "string",
    "struct",
    "subprocess",
    "sys",
    "tempfile",
    "textwrap",
    "threading",
    "time",
    "timeit",
    "traceback",
    "types",
    "typing",
    "unicodedata",
    "urllib",
    "uuid",
    "warnings",
    "weakref",
    "xml",
    "zipfile",
    "zlib",
    "__future__",
}
PROJECT_PKGS = {
    "app",
    "config",
    "core",
    "retrieval",
    "services",
    "indexing",
    "scripts",
    "templates",
    "table_extractor",
    "rag",
    "rag_eval_cache",
    "retrieve",
    "retrieval_cache",
    "source_preview_service",
    "upload_service",
    "tests",
}

# import 顶层包名 -> requirements 中声明的规范包名（大小写/连字符差异归一化）。
NORMALIZE = {
    "yaml": "pyyaml",
    "dotenv": "python-dotenv",
    "multipart": "python-multipart",
    "jose": "python-jose",
    "docx": "python-docx",
    "prometheus_client": "prometheus-client",
    "pydantic_settings": "pydantic-settings",
    "langchain_chroma": "langchain-chroma",
    "langchain_community": "langchain-community",
    "langchain_core": "langchain-core",
    "langchain_text_splitters": "langchain-text-splitters",
    "langchain_huggingface": "langchain-huggingface",
    "langchain_openai": "langchain-openai",
    "win32com": "pywin32",
    "pythoncom": "pywin32",
}

# langchain-* 家族：同源，一条基声明可覆盖全部子包（发散映射）。
LANGCONTAINER = {
    "langchain_chroma",
    "langchain_community",
    "langchain_core",
    "langchain_text_splitters",
    "langchain_huggingface",
    "langchain_openai",
    "langchain",
    "langgraph",
}


def declared_packages() -> set[str]:
    declared = set()
    for line in REQ_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # 去掉版本约束/索引标记，得到包名。
        name = re.split(r"\s*[<>=!~]\s*|;", line)[0]
        name = name.split("[")[0]
        # 去掉常量/注释里非包名的行
        if line.startswith("-") or name.lower() in {
            "-r",
            "git+",
            "https:",
            "http:",
        }:
            continue
        if name:
            declared.add(name.lower())
    return declared


def collect_imports() -> set[str]:
    files: list[Path] = []
    for sub in SCAN_SUBDIRS:
        folder = ROOT / sub
        if folder.is_dir():
            files.extend(folder.rglob("*.py"))
    for f in SCAN_FILES:
        p = ROOT / f
        if p.exists():
            files.append(p)

    imported: set[str] = set()
    for path in files:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                # 相对导入（如 `from .foo import ...`）指向项目内部模块，不属于第三方依赖。
                if node.level and node.level > 0:
                    continue
                if node.module:
                    imported.add(node.module.split(".")[0])
    return imported


def main() -> int:
    declared = declared_packages()
    imports = collect_imports()
    normalized_declared = {NORMALIZE.get(p, p) for p in declared}

    # langchain 家族：任一子包已声明即视为覆盖（传递依赖会安装 base）。
    lang_declared = bool({p for p in normalized_declared if p.startswith("langchain")})
    missing = set()
    for name in sorted(imports):
        if name.lower() in STDLIB or name in PROJECT_PKGS:
            continue
        if name in LANGCONTAINER:
            if not lang_declared:
                missing.add("-".join(["langchain"]))
            continue
        norm = NORMALIZE.get(name, name)
        if norm.lower() not in normalized_declared:
            missing.add(norm)

    if missing:
        print("发现源码导入但 requirements.txt 未声明的第三方包：")
        for m in sorted(missing):
            print(f"  - {m}")
        return 1 if "--fail" in sys.argv else 0
    print("依赖审计通过：所有第三方导入均已在 requirements.txt 中声明。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
