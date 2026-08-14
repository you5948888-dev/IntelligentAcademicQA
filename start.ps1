# AgentFlow 启动脚本
# 使用方法：.\start.ps1

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  AgentFlow - 智能学业问答系统" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# 检查Python
Write-Host "[1/3] 检查环境..." -ForegroundColor Yellow
$pythonVersion = python --version 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "  ✗ Python未安装" -ForegroundColor Red
    exit 1
}
Write-Host "  ✓ Python: $pythonVersion" -ForegroundColor Green

# 检查依赖
Write-Host "[2/3] 检查依赖..." -ForegroundColor Yellow
pip install -q fastapi uvicorn sqlalchemy pyyaml python-dotenv 2>$null
Write-Host "  ✓ 依赖检查完成" -ForegroundColor Green

# 启动服务
Write-Host "[3/3] 启动服务..." -ForegroundColor Yellow
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  访问地址：" -ForegroundColor Cyan
Write-Host "  - 问答页面: http://localhost:8089" -ForegroundColor Cyan
Write-Host "  - 知识库管理: http://localhost:8089/admin/knowledge" -ForegroundColor Cyan
Write-Host "  - API文档: http://localhost:8089/docs" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

python app/main.py
