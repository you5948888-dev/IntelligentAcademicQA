"""便捷启动入口，等价于 `python -m app.main`。

应用装配全部在 `app/main.py`：`app/` 是包，`__init__.py` 为空，
因此这里必须从 `app.main` 导入应用实例（`from app import app` 会 ImportError）。
"""

import uvicorn

from app.main import app

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8089)
