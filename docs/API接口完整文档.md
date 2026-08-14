# API接口完整文档

本文档详细描述系统的所有API接口。

---

## 基础信息

- **Base URL**: `http://localhost:8089`
- **认证方式**: Bearer Token (JWT)
- **内容类型**: application/json

---

## 一、认证接口

### 1.1 用户登录

**POST** `/api/auth/login`

**请求体：**
```json
{
  "username": "string",
  "password": "string"
}
```

**响应：**
```json
{
  "status": "success",
  "data": {
    "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
    "token_type": "bearer",
    "expires_in": 3600,
    "user": {
      "id": 1,
      "username": "admin",
      "nickname": "管理员",
      "is_admin": true
    }
  }
}
```

### 1.2 用户注册

**POST** `/api/auth/register`

**请求体：**
```json
{
  "username": "string",
  "password": "string",
  "email": "string (optional)",
  "nickname": "string (optional)"
}
```

### 1.3 获取当前用户

**GET** `/api/auth/me`

**请求头：**
```
Authorization: Bearer <token>
```

### 1.4 刷新Token

**POST** `/api/auth/refresh`

---

## 二、对话接口

### 2.1 创建对话

**POST** `/api/conversations`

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
    "title": "新对话",
    "created_at": "2026-08-14T10:00:00"
  }
}
```

### 2.2 获取对话列表

**GET** `/api/conversations`

**查询参数：**
- `user_id` (可选): 用户ID
- `limit` (默认50): 返回数量
- `offset` (默认0): 偏移量

### 2.3 获取对话详情

**GET** `/api/conversations/{id}`

### 2.4 更新对话标题

**PUT** `/api/conversations/{id}/title`

**请求体：**
```json
{
  "title": "新标题"
}
```

### 2.5 删除对话

**DELETE** `/api/conversations/{id}`

### 2.6 添加消息

**POST** `/api/conversations/{id}/messages`

**请求体：**
```json
{
  "role": "user",
  "content": "消息内容",
  "metadata": {}
}
```

### 2.7 获取消息历史

**GET** `/api/conversations/{id}/messages`

---

## 三、问答接口

### 3.1 流式问答

**POST** `/chat/stream`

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
```
data: {"chunk": "根据"}
data: {"chunk": "培养方案"}
data: {"chunk": "，人工"}
...
```

---

## 四、反馈接口

### 4.1 提交反馈

**POST** `/api/feedbacks`

**请求体：**
```json
{
  "message_id": 1,
  "rating": 5,
  "comment": "回答很有帮助",
  "feedback_type": "rating"
}
```

### 4.2 获取反馈统计

**GET** `/api/feedbacks/statistics`

### 4.3 获取最近反馈

**GET** `/api/feedbacks/recent`

---

## 五、推荐接口

### 5.1 获取问题推荐

**GET** `/api/recommendations`

**查询参数：**
- `conversation_id` (可选): 对话ID
- `limit` (默认5): 推荐数量

### 5.2 获取相似问题

**GET** `/api/recommendations/similar`

**查询参数：**
- `question`: 用户问题
- `limit` (默认5): 推荐数量

---

## 六、知识库接口

### 6.1 获取文档列表

**GET** `/api/knowledge-base/documents`

### 6.2 获取文档详情

**GET** `/api/knowledge-base/documents/{id}`

### 6.3 删除文档

**DELETE** `/api/knowledge-base/documents/{id}`

### 6.4 获取知识库统计

**GET** `/api/knowledge-base/statistics`

---

## 七、智能体接口

### 7.1 获取智能体列表

**GET** `/api/agents`

### 7.2 测试路由判断

**GET** `/api/agents/routing/test`

**查询参数：**
- `query`: 测试问题

**响应：**
```json
{
  "status": "success",
  "data": {
    "query": "对比人工智能和计算机专业的区别",
    "complexity": 0.8,
    "use_agents": true,
    "enabled_agents": ["qa", "reviewer", "recommender"],
    "mode": "auto"
  }
}
```

### 7.3 获取路由配置

**GET** `/api/agents/routing/config`

### 7.4 更新路由配置

**PUT** `/api/agents/routing/config`

**请求体：**
```json
{
  "enabled": true,
  "mode": "auto",
  "threshold": 0.6,
  "agents": ["qa", "reviewer", "recommender"]
}
```

### 7.5 获取路由示例

**GET** `/api/agents/routing/examples`

---

## 八、高级功能接口

### 8.1 获取对话上下文

**GET** `/api/advanced/memory/context`

**查询参数：**
- `user_id` (可选)
- `conversation_id` (可选)
- `max_tokens` (默认2000)

### 8.2 添加消息到记忆

**POST** `/api/advanced/memory/message`

### 8.3 搜索历史记忆

**GET** `/api/advanced/memory/search`

### 8.4 评估答案质量

**POST** `/api/advanced/reflection/evaluate`

**请求体：**
```json
{
  "query": "人工智能专业学分要求",
  "answer": "最低160学分",
  "context": "培养方案显示..."
}
```

**响应：**
```json
{
  "status": "success",
  "data": {
    "quality_score": 85.5,
    "quality_level": "good",
    "issues": [],
    "suggestions": [],
    "need_regenerate": false
  }
}
```

### 8.5 获取待审核列表

**GET** `/api/advanced/review/pending`

### 8.6 批准审核

**POST** `/api/advanced/review/{id}/approve`

### 8.7 拒绝审核

**POST** `/api/advanced/review/{id}/reject`

### 8.8 修改答案

**POST** `/api/advanced/review/{id}/modify`

### 8.9 获取审核统计

**GET** `/api/advanced/review/statistics`

---

## 九、评估接口

### 9.1 单样本评估

**POST** `/api/evaluation/evaluate`

**请求体：**
```json
{
  "query": "人工智能专业学分要求",
  "answer": "最低160学分",
  "contexts": ["培养方案显示..."],
  "ground_truth": "160学分"
}
```

**响应：**
```json
{
  "status": "success",
  "data": {
    "retrieval": {
      "context_relevancy": 0.85,
      "context_precision": 0.90,
      "context_recall": 0.80
    },
    "generation": {
      "faithfulness": 0.95,
      "answer_relevancy": 0.88,
      "correctness": 0.92
    },
    "overall_score": 0.88
  }
}
```

### 9.2 批量评估

**POST** `/api/evaluation/evaluate/batch`

### 9.3 获取评估指标说明

**GET** `/api/evaluation/metrics`

---

## 十、监控接口

### 10.1 健康检查

**GET** `/health`

**响应：**
```json
{
  "status": "healthy",
  "timestamp": "2026-08-14T10:00:00",
  "uptime": 3600,
  "checks": {
    "database": "healthy",
    "cache": "healthy"
  }
}
```

### 10.2 系统指标

**GET** `/metrics`

### 10.3 系统信息

**GET** `/info`

### 10.4 Prometheus指标

**GET** `/metrics/prometheus`

---

## 错误响应格式

所有错误响应格式：

```json
{
  "status": "error",
  "code": 1001,
  "message": "错误信息",
  "detail": "详细信息"
}
```

### 错误码

| 错误码 | 说明 |
|--------|------|
| 1000 | 未知错误 |
| 1001 | 参数错误 |
| 1002 | 资源不存在 |
| 1003 | 未授权 |
| 1004 | 禁止访问 |
| 1005 | 请求过于频繁 |
| 2001 | 查询过长 |
| 2002 | 查询为空 |
| 3001 | LLM超时 |
| 3002 | LLM限流 |
| 4001 | 检索错误 |
| 5001 | 数据库错误 |

---

## 请求限流

| 接口 | 限制 |
|------|------|
| `/api/auth/login` | 5次/分钟 |
| `/api/auth/register` | 3次/分钟 |
| `/chat/stream` | 20次/分钟 |
| 其他接口 | 100次/分钟 |

---

## WebSocket接口（规划中）

**ws** `/ws/chat`

实时双向通信，支持流式问答和实时通知。
