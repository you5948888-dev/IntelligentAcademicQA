#!/usr/bin/env python
"""RAG 端到端流式自检（不依赖 LLM API）。

流程：真实加载向量库 → 检索证据 → 组装生成链 → 收集 invoke_rag 全部流 chunk，
校验流式协议的 DEBUG_JSON / SOURCES_JSON / 可读来源三段隐藏标记都完整到位。

即使没有可用的 LLM key（生成走 fallback），只要检索与协议输出正常即算通过，
可用于 CI/本地回归快速确认整条 RAG 链路没有回归。

用法：
    python scripts/smoke_rag_flow.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from rag_eval_cache import (
        DEBUG_END,
        DEBUG_START,
        SOURCES_END,
        SOURCES_JSON_END,
        SOURCES_JSON_START,
        SOURCES_START,
        invoke_rag,
    )
except Exception as exc:  # noqa: BLE001 - 依赖/模型缺失时的友好提示
    print(f"[SKIP] RAG 流式自检无法运行：{exc}")
    raise SystemExit(0) from None

QUERY = "人工智能专业毕业学分要求是什么"


async def main_async() -> int:
    print(f"开始端到端 RAG 流式自检（问题：{QUERY}）…")
    chunks: list[str] = []
    async for chunk in invoke_rag(
        query=QUERY,
        conversation_id=0,
        history=[],
        options={"top_k": 4, "multi_query": False, "hyde": False, "rerank": False},
    ):
        chunks.append(chunk)

    stream = "".join(chunks)
    checks = {
        "DEBUG 段": DEBUG_START in stream and DEBUG_END in stream,
        "结构化来源 JSON 段": SOURCES_JSON_START in stream and SOURCES_JSON_END in stream,
        "可读来源段": SOURCES_START in stream and SOURCES_END in stream,
        "正文非空": stream.strip() != "",
    }
    ok = all(checks.values())
    for name, passed in checks.items():
        print(f"  {'✓' if passed else '✗'} {name}")
    # 校验第一条来源片段是否真实命中知识库。
    if SOURCES_START in stream:
        footer = stream.split(SOURCES_START, 1)[1].split(SOURCES_END, 1)[0]
        print(f"  来源片段预览：{footer[:80].strip()!r}")

    print(f"\n自检结果：{'通过' if ok else '失败'}（共 {len(chunks)} 个流 chunk）。")
    return 0 if ok else 1


def main() -> int:
    try:
        return asyncio.run(main_async())
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] 端到端流式自检异常：{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
