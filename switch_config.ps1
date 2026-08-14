# 配置切换脚本
# 使用方法：.\switch_config.ps1 public 或 .\switch_config.ps1 internal

param(
    [Parameter(Mandatory=$true)]
    [ValidateSet("public", "internal")]
    [string]$Mode
)

$envFile = ".env"

if ($Mode -eq "public") {
    if (Test-Path ".env.public") {
        Copy-Item ".env.public" $envFile -Force
        Write-Host "✅ 已切换到公网配置" -ForegroundColor Green
        Write-Host "   模型: DeepSeek" -ForegroundColor Cyan
        Write-Host "   向量模型: 本地BGE" -ForegroundColor Cyan
    } else {
        Write-Host "❌ .env.public 文件不存在" -ForegroundColor Red
    }
}
elseif ($Mode -eq "internal") {
    if (Test-Path ".env.internal") {
        Copy-Item ".env.internal" $envFile -Force
        Write-Host "✅ 已切换到内网配置" -ForegroundColor Green
        Write-Host "   模型: Qwen3-32B（内网）" -ForegroundColor Cyan
        Write-Host "   向量模型: BGE-M3（内网）" -ForegroundColor Cyan
    } else {
        Write-Host "❌ .env.internal 文件不存在" -ForegroundColor Red
    }
}

Write-Host ""
Write-Host "当前配置:" -ForegroundColor Yellow
Get-Content $envFile | Select-String "LLM_MODEL|INTERNAL_API_BASE|DEEPSEEK_API_KEY" | ForEach-Object { Write-Host "   $_" }
