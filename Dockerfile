# ============================================================
# 智能学业问答系统 - Dockerfile
# ============================================================
# 基于 Python 3.10 构建镜像，支持 GPU 和 CPU 两种运行模式。
# 构建命令：
#   docker build -t academic-qa .
# 运行命令：
#   docker run -p 8089:8089 --env-file .env academic-qa
# ============================================================

FROM python:3.10-slim

# 设置工作目录
WORKDIR /app

# 安装系统依赖（PDF 解析、Word 转换等需要）
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

# 先复制依赖文件，利用 Docker 缓存层加速构建
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目源码
COPY . .

# 创建运行时所需目录
RUN mkdir -p knowledge_base/uploads vectorstore .cache/converted_docs

# 暴露服务端口
EXPOSE 8089

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import urllib.request,json; json.loads(urllib.request.urlopen('http://127.0.0.1:8089/health').read())" || exit 1

# 启动命令
CMD ["python", "app.py"]
