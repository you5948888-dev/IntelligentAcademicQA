"""系统 Web 入口（薄壳）。

应用本体已统一到 `app/` 包：页面、`/chat/stream`、上传/重建/缓存等端点都在
`app.main.create_app()` 里注册。本文件只做两件事：

- 复用包应用实例，保证 `python app.py` 与 `python -m app.main` 启动的是同一个应用
  （同一批路由、同一套中间件），不再有第二套重复实现；
- 以模块级名称保留 `trim_session_history`（历史对外可见函数），其实现已迁至
  `app/memory/conversation_memory.py`。
"""

import uvicorn

from app.core import get_config
from app.main import app
from app.memory.conversation_memory import trim_session_history

__all__ = ["app", "trim_session_history"]


if __name__ == "__main__":
    # 与 `python -m app.main` 读同一份 config（默认 127.0.0.1:8089）。
    host = get_config("server.host", "127.0.0.1")
    port = get_config("server.port", 8089)
    uvicorn.run(app, host=host, port=port)
