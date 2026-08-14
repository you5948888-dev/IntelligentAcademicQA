@echo off
chcp 65001 >nul
echo ========================================
echo   AgentFlow - ????????
echo ========================================
echo.

echo [1/3] ????...
python --version >nul 2>&1
if errorlevel 1 (
    echo   [FAIL] Python???
    pause
    exit /b 1
)
echo   [OK] Python???

echo [2/3] ????...
pip install -q fastapi uvicorn sqlalchemy pyyaml python-dotenv >nul 2>&1
echo   [OK] ??????

echo [3/3] ????...
echo.
echo ========================================
echo   ?????
echo   - ????: http://localhost:8089
echo   - ?????: http://localhost:8089/admin/knowledge
echo   - API??: http://localhost:8089/docs
echo ========================================
echo.

python app/main.py
pause
