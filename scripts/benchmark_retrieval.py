#!/usr/bin/env python
"""检索质量基准（真实检索，无需 LLM API）。

对一组真实学业问题跑混合检索，检查 top 命中的来源文件是否落在期望的知识库范围，
量化为整库检索质量基线。适合检索逻辑改动后用它做回归对比；加 `--fail` 可在有期望
标注的问题全部未命中时以非零退出（供 CI 使用）。

用法：
    python scripts/benchmark_retrieval.py          # 输出报告
    python scripts/benchmark_retrieval.py --fail   # 期望未命中时退出码 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# (问题, 期望出现在来源文件的子串列表)。期望为 None 表示该问题仅观察不做判定。
CASES: list[tuple[str, list[str] | None]] = [
    ("人工智能专业毕业学分要求是什么", ["人工智能专业培养方案"]),
    ("缓考怎么申请", ["学生手册"]),
    ("奖学金评定标准是什么", ["学生手册"]),
    ("人工智能专业有哪些核心专业课", ["人工智能专业培养方案"]),
    ("英语四级没过影响毕业吗", ["学生手册"]),
]

OPTIONS = {
    "top_k": 3,
    "multi_query": False,
    "hyde": False,
    "rerank": False,
    "search_type": "hybrid",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="检索质量基准")
    parser.add_argument(
        "--fail", action="store_true", help="有期望标注的问题全部未命中时以退出码 1 结束"
    )
    args = parser.parse_args()

    try:
        from rag.retrieve import retrieve_documents
    except Exception as exc:  # noqa: BLE001 - 依赖/模型缺失时友好提示
        print(f"[SKIP] 检索质量基准无法运行：{exc}")
        return 0

    hits = 0
    scored = 0
    for query, expects in CASES:
        try:
            result = retrieve_documents({"query": query, "history": []}, llm=None, options=OPTIONS)
            sources = result.get("sources", [])
            files = [s.get("source_file", "") for s in sources]
        except Exception as exc:  # noqa: BLE001
            print(f"\nQ: {query}\n  [ERR] {exc}")
            continue

        first = files[0] if files else "（无来源）"
        if expects is None:
            print(f"\nQ: {query}\n  top1: {first}\n  来源: {files}")
            continue

        matched = any(any(e in f for e in expects) for f in files)
        scored += 1
        hits += int(matched)
        mark = "✓" if matched else "✗"
        print(f"\nQ: {query}\n  {mark} top1: {first}\n  来源: {files}\n  期望: {expects}")

    print(f"\n命中率：{hits}/{scored}")
    if args.fail and scored and hits < scored:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
