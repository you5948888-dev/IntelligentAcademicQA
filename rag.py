import asyncio

from rag_eval_cache import chat_history, invoke_rag


async def demo():
    query_list = [
        "人工智能专业毕业学分要求是什么",
        "奖学金评定办法在学生手册哪一部分",
    ]

    for query in query_list:
        print(f"===== 查询: {query} =====")
        async for chunk in invoke_rag(
            query=query,
            conversation_id=1,
            history=chat_history,
            options={
                "search_type": "hybrid",
                "top_k": 6,
                "multi_query": True,
                "hyde": True,
                "rerank": True,
            },
        ):
            print(chunk, end="", flush=True)
        print("\n")


if __name__ == "__main__":
    asyncio.run(demo())
