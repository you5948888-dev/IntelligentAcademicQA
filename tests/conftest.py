"""全局测试配置。

本项目不使用 TensorFlow：在收集任何测试模块前关闭 transformers 的 TF 后端探测，
避免其自动 import tensorflow 触发 Windows DLL 初始化冲突（同时让整套用例的
收集从分钟级降到秒级）。
"""

import os

os.environ.setdefault("USE_TF", "0")
