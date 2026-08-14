"""API使用示例。

演示如何调用系统API。"""

import httpx
import json


BASE_URL = "http://localhost:8089"


def example_chat():
    """示例：问答"""
    print("=== 问答示例 ===")
    
    response = httpx.post(
        f"{BASE_URL}/chat/stream",
        json={
            "query": "人工智能专业毕业学分要求是什么？",
            "model": "deepseek-chat",
        },
        stream=True,
    )
    
    print("回答: ", end="")
    for line in response.iter_lines():
        if line.startswith("data: "):
            data = json.loads(line[6:])
            if "chunk" in data:
                print(data["chunk"], end="", flush=True)
    print()


def example_upload():
    """示例：上传文档"""
    print("\n=== 上传文档示例 ===")
    
    # 创建测试文件
    test_file = "test_upload.txt"
    with open(test_file, "w") as f:
        f.write("这是一个测试文档。")
    
    with open(test_file, "rb") as f:
        response = httpx.post(
            f"{BASE_URL}/api/knowledge-base/upload",
            files={"file": (test_file, f)},
            data={"doc_type": "other", "auto_detect": "true"},
        )
    
    print(f"状态: {response.json()['status']}")
    print(f"响应: {response.json()}")


def example_documents():
    """示例：获取文档列表"""
    print("\n=== 文档列表示例 ===")
    
    response = httpx.get(f"{BASE_URL}/api/knowledge-base/documents")
    data = response.json()
    
    print(f"文档数量: {len(data.get('data', {}).get('documents', []))}")


def example_statistics():
    """示例：获取统计"""
    print("\n=== 统计信息示例 ===")
    
    response = httpx.get(f"{BASE_URL}/api/knowledge-base/statistics")
    data = response.json()
    
    print(f"统计: {json.dumps(data, indent=2, ensure_ascii=False)}")


def example_recommendations():
    """示例：获取推荐"""
    print("\n=== 推荐示例 ===")
    
    response = httpx.get(
        f"{BASE_URL}/api/recommendations",
        params={"limit": 3},
    )
    data = response.json()
    
    print(f"推荐: {data}")


if __name__ == "__main__":
    print("AgentFlow API 使用示例")
    print("=" * 50)
    
    try:
        # 检查服务是否运行
        httpx.get(BASE_URL, timeout=2)
        
        example_chat()
        example_documents()
        example_statistics()
        
    except httpx.ConnectError:
        print("错误: 服务未启动，请先运行 python app/main.py")
    except Exception as e:
        print(f"错误: {e}")
