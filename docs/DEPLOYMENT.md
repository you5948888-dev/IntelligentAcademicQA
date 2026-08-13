# 智能学业问答系统 - 部署文档

## 概述

本文档描述智能学业问答系统的部署方式，包括本地开发、Docker部署和生产环境部署。

## 环境要求

### Python环境
- Python 3.10+
- pip 或 conda

### 系统依赖
- Git
- 网络访问（下载模型）

### 硬件要求
- 内存: 8GB+（推荐16GB）
- 磁盘: 10GB+（模型和数据）
- GPU: 可选（加速推理）

## 本地开发部署

### 1. 克隆仓库

```bash
git clone https://github.com/you5948888-dev/IntelligentAcademicQA.git
cd IntelligentAcademicQA
```

### 2. 创建虚拟环境

```bash
# 使用venv
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate     # Windows

# 或使用conda
conda create -n academic_qa python=3.10
conda activate academic_qa
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 配置环境变量

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑.env文件
# TONGYI_API_KEY=your-api-key-here
```

### 5. 下载模型

下载以下模型并放置到对应目录：

- **Embedding模型**: `bge-base-zh-v1.5/`
  - 下载地址: https://huggingface.co/BAAI/bge-base-zh-v1.5
  
- **Reranker模型**: `bge-reranker-base/`
  - 下载地址: https://huggingface.co/BAAI/bge-reranker-base

### 6. 初始化数据库

```bash
python scripts/init_db.py
```

### 7. 构建知识库

```bash
# 将文档放入knowledge_base/目录
python indexing.py
```

### 8. 启动服务

```bash
# 开发模式
python app/main.py

# 或使用uvicorn
uvicorn app.main:app --host 127.0.0.1 --port 8089 --reload
```

访问 http://127.0.0.1:8089

## Docker部署

### 1. 构建镜像

```bash
docker build -t academic-qa .
```

### 2. 运行容器

```bash
# 前台运行
docker run -p 8089:8089 academic-qa

# 后台运行
docker run -d -p 8089:8089 --name academic-qa academic-qa

# 挂载数据目录
docker run -d -p 8089:8089 \
  -v ./data:/app/data \
  -v ./logs:/app/logs \
  -v ./knowledge_base:/app/knowledge_base \
  --name academic-qa academic-qa
```

### 3. Docker Compose

```bash
# 启动
docker-compose up -d

# 查看日志
docker-compose logs -f

# 停止
docker-compose down
```

## 生产环境部署

### 1. 使用Gunicorn

```bash
pip install gunicorn

gunicorn app.main:app \
  --workers 4 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8089 \
  --timeout 120 \
  --access-logfile logs/access.log \
  --error-logfile logs/error.log
```

### 2. 使用Nginx反向代理

```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://127.0.0.1:8089;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        
        # SSE支持
        proxy_buffering off;
        proxy_cache off;
        proxy_http_version 1.1;
        proxy_set_header Connection '';
        chunked_transfer_encoding off;
    }
}
```

### 3. 使用Systemd服务

创建 `/etc/systemd/system/academic-qa.service`:

```ini
[Unit]
Description=Academic QA System
After=network.target

[Service]
Type=notify
User=www-data
Group=www-data
WorkingDirectory=/path/to/IntelligentAcademicQA
Environment="PATH=/path/to/venv/bin"
ExecStart=/path/to/venv/bin/gunicorn app.main:app \
    --workers 4 \
    --worker-class uvicorn.workers.UvicornWorker \
    --bind 0.0.0.0:8089
ExecReload=/bin/kill -s HUP $MAINPID
KillMode=mixed
TimeoutStopSec=5
PrivateTmp=true

[Install]
WantedBy=multi-user.target
```

启动服务：

```bash
sudo systemctl daemon-reload
sudo systemctl start academic-qa
sudo systemctl enable academic-qa
sudo systemctl status academic-qa
```

## 环境变量配置

### .env文件

```bash
# LLM配置
TONGYI_API_KEY=your-tongyi-api-key
# 或
OPENAI_API_KEY=your-openai-api-key

# 服务器配置
HOST=0.0.0.0
PORT=8089

# 数据库配置
DATABASE_URL=sqlite:///data/app.db

# 日志配置
LOG_LEVEL=INFO
LOG_DIR=logs
```

### config.yaml

```yaml
server:
  host: "0.0.0.0"
  port: 8089
  workers: 4

llm:
  provider: "tongyi"
  model: "qwen-turbo"

database:
  url: "sqlite:///data/app.db"

logging:
  level: "INFO"
  dir: "logs"
```

## 数据备份

### 备份脚本

```bash
#!/bin/bash
# backup.sh

BACKUP_DIR="backups/$(date +%Y%m%d_%H%M%S)"
mkdir -p $BACKUP_DIR

# 备份数据库
cp data/app.db $BACKUP_DIR/

# 备份向量库
cp -r vectorstore/ $BACKUP_DIR/

# 备份知识库
cp -r knowledge_base/ $BACKUP_DIR/

# 备份配置
cp config/config.yaml $BACKUP_DIR/
cp .env $BACKUP_DIR/

echo "备份完成: $BACKUP_DIR"
```

### 定时备份

```bash
# 添加到crontab
0 2 * * * /path/to/backup.sh
```

## 监控

### 健康检查

```bash
curl http://localhost:8089/health
```

### 日志查看

```bash
# 实时日志
tail -f logs/app.log

# 错误日志
tail -f logs/error.log

# 访问日志
tail -f logs/access.log
```

### 性能监控

```bash
# 查看进程
ps aux | grep academic-qa

# 查看端口
netstat -tlnp | grep 8089

# 查看资源使用
htop
```

## 故障排查

### 常见问题

1. **端口被占用**
   ```bash
   lsof -i :8089
   kill -9 <PID>
   ```

2. **模型加载失败**
   - 检查模型路径
   - 检查模型文件完整性
   - 检查磁盘空间

3. **数据库错误**
   ```bash
   # 重新初始化数据库
   python scripts/init_db.py
   ```

4. **内存不足**
   - 减少worker数量
   - 增加swap空间
   - 升级硬件

### 日志级别

修改 `config.yaml`:

```yaml
logging:
  level: "DEBUG"  # DEBUG/INFO/WARNING/ERROR
```

## 安全建议

1. **HTTPS**: 使用SSL证书
2. **防火墙**: 只开放必要端口
3. **API密钥**: 使用环境变量
4. **限流**: 配置请求限制
5. **备份**: 定期备份数据
6. **更新**: 定期更新依赖

## 性能优化

1. **增加worker数量**
2. **使用Redis缓存**
3. **启用Gzip压缩**
4. **使用CDN**
5. **数据库索引优化**
6. **向量库分片**
