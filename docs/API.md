# 智能学业问答系统 - API文档

## 概述

本文档描述智能学业问答系统的REST API接口。

基础URL: `http://localhost:8089`

## 对话管理 API

### 创建对话

**POST** `/api/conversations`

创建一个新的对话会话。

**请求体：**
```json
{
  "title": "新对话",
  "user_id": null
}
```

**响应：**
```json
{
  "status": "success",
  "data": {
    "id": 1,
    "user_id": null,
    "title": "新对话",
    "is_active": true,
    "created_at": "2026-08-13T23:00:00",
    "updated_at": "2026-08-13T23:00:00",
    "message_count": 0
  }
}
```

### 获取对话列表

**GET** `/api/conversations`

获取对话列表，支持分页和用户过滤。

**查询参数：**
- `user_id` (可选): 用户ID
- `limit` (默认50): 返回数量
- `offset` (默认0): 偏移量

**响应：**
```json
{
  "status": "success",
  "data": [
    {
      "id": 1,
      "title": "人工智能专业毕业要求",
      "message_count": 5,
      "created_at": "2026-08-13T23:00:00"
    }
  ]
}
```

### 获取对话详情

**GET** `/api/conversations/{conversation_id}`

获取对话详情，包含所有消息。

**响应：**
```json
{
  "status": "success",
  "data": {
    "id": 1,
    "title": "人工智能专业毕业要求",
    "messages": [
      {
        "id": 1,
        "role": "user",
        "content": "人工智能专业毕业学分要求是什么？",
        "created_at": "2026-08-13T23:00:00"
      },
      {
        "id": 2,
        "role": "assistant",
        "content": "根据培养方案...",
        "created_at": "2026-08-13T23:00:01"
      }
    ]
  }
}
```

### 更新对话标题

**PUT** `/api/conversations/{conversation_id}/title`

更新对话标题。

**请求体：**
```json
{
  "title": "新标题"
}
```

### 删除对话

**DELETE** `/api/conversations/{conversation_id}`

软删除对话。

### 添加消息

**POST** `/api/conversations/{conversation_id}/messages`

向对话添加消息。

**请求体：**
```json
{
  "role": "user",
  "content": "消息内容",
  "metadata": {}
}
```

### 获取消息历史

**GET** `/api/conversations/{conversation_id}/messages`

获取对话的消息历史。

## 反馈 API

### 提交反馈

**POST** `/api/feedbacks`

提交对回答的反馈。

**请求体：**
```json
{
  "message_id": 1,
  "user_id": null,
  "rating": 5,
  "comment": "回答很有帮助",
  "feedback_type": "rating"
}
```

**反馈类型：**
- `rating`: 评分
- `correction`: 纠错
- `suggestion`: 建议

### 获取反馈统计

**GET** `/api/feedbacks/statistics`

获取反馈统计数据。

**响应：**
```json
{
  "status": "success",
  "data": {
    "total_count": 100,
    "rating_count": 80,
    "avg_rating": 4.2,
    "rating_distribution": {
      "1": 5,
      "2": 10,
      "3": 15,
      "4": 25,
      "5": 25
    },
    "comment_count": 50
  }
}
```

### 获取最近反馈

**GET** `/api/feedbacks/recent`

获取最近的反馈列表。

## 推荐 API

### 获取问题推荐

**GET** `/api/recommendations`

获取问题推荐。

**查询参数：**
- `conversation_id` (可选): 对话ID，用于上下文推荐
- `limit` (默认5): 推荐数量

**响应：**
```json
{
  "status": "success",
  "data": [
    "人工智能专业毕业学分要求是什么？",
    "计算机科学与技术专业培养方案在哪里查看？",
    "如何申请奖学金？"
  ]
}
```

### 获取相似问题

**GET** `/api/recommendations/similar`

获取相似问题推荐。

**查询参数：**
- `question`: 用户问题
- `limit` (默认5): 推荐数量

## 知识库管理 API

### 获取文档列表

**GET** `/api/knowledge-base/documents`

获取知识库文档列表。

**查询参数：**
- `status` (可选): 文档状态过滤
- `limit` (默认50): 返回数量
- `offset` (默认0): 偏移量

### 获取文档详情

**GET** `/api/knowledge-base/documents/{document_id}`

获取文档详情。

### 删除文档

**DELETE** `/api/knowledge-base/documents/{document_id}`

删除文档。

### 获取知识库统计

**GET** `/api/knowledge-base/statistics`

获取知识库统计数据。

**响应：**
```json
{
  "status": "success",
  "data": {
    "total_documents": 50,
    "status_counts": {
      "pending": 5,
      "processing": 2,
      "completed": 40,
      "failed": 3
    },
    "total_chunks": 1000,
    "total_size_bytes": 104857600,
    "total_size_mb": 100
  }
}
```

## 问答 API

### 流式问答

**POST** `/chat/stream`

流式问答接口。

**请求体：**
```json
{
  "query": "人工智能专业毕业学分要求是什么？",
  "conversation_id": 1,
  "options": {
    "search_type": "hybrid",
    "top_k": 6,
    "multi_query": true,
    "hyde": true,
    "rerank": true
  }
}
```

**响应：** Server-Sent Events (SSE)

## 错误响应

所有API在出错时返回统一格式：

```json
{
  "status": "error",
  "code": 1001,
  "message": "错误信息",
  "detail": "详细信息"
}
```

**错误码：**
- 1xxx: 通用错误
- 2xxx: 业务错误
- 3xxx: LLM错误
- 4xxx: 检索错误
- 5xxx: 系统错误
