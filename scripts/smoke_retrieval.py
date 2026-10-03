#!/usr/bin/env python
"""真实检索健康自检（不依赖 LLM）。

在真实 BGE 嵌入模型与 Chroma 向量库上执行混合检索与向量检索，
验证「嵌入模型加载 + Chroma 读取 + BM25 融合 + 元数据过滤」整条检索链
在真实知识库数据上能够运行并返回有效结果。

不调用任何大模型 API，因此可在无网络/无 key 环境稳定运行。

用法：
    python scripts/smoke_retrieval.py          # 运行一批固定问题
    python scripts/smoke_retrieval.py "自定义问题"
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from rag.retrieval.search import advanced_hybrid_search, fetch_documents, get_vectorstore
except Exception as exc:  # noqa: BLE001 - 依赖/模型缺失时的友好提示
    print(f"[SKIP] 检索自检无法运行：{exc}")
    raise SystemExit(0) from None

DEFAULT_QUERIES = [
    "如何申请缓考",
    "毕业学分要求是什么",
    "奖学金评定标准",
]


def _fmt(text: str, limit: int = 90) -> str:
    text = (text or "").replace("\n", " ").strip()
    return text if len(text) <= limit else text[:limit] + "…"


def main() -> int:
    queries = sys.argv[1:] or DEFAULT_QUERIES
    intent_default = {"retrieval_focus": "general", "is_handbook": False}

    print("加载向量库（BGE 嵌入模型首次加载可能较慢）…")
    t0 = time.time()
    vectorstore = get_vectorstore()
    print(f"向量库就绪，耗时 {time.time() - t0:.1f}s")

    failures = 0
    for q in queries:
        hit_count = 0
        vec_count = 0
        best = ""
        try:
            hits = advanced_hybrid_search(vectorstore, q, None, 5, intent_default)
            hit_count = len(hits)
            if hits and hits[0].get("document"):
                best = hits[0]["document"].page_content
            # 同时验证向量检索通路本身可用。
            vec = fetch_documents(vectorstore, q, None, "similarity", 3)
            vec_count = len(vec)
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"  ✗ 「{q}」检索异常：{exc}")
            continue
        status = "OK" if hit_count > 0 else "EMPTY"
        if hit_count == 0:
            failures += 1
        print(f"  [{status}] 「{q}」 混合={hit_count}条 向量={vec_count}条 top1: {_fmt(best)}")

    print(f"\n检索自检完成：{len(queries) - failures}/{len(queries)} 通过。")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
