@echo off
chcp 65001 >nul
echo ========================================
echo   AI 论文问答助手 - FastAPI 服务
echo ========================================
echo.
echo 服务启动中...
echo 浏览器将在几秒后自动打开
echo.
echo 访问地址: http://localhost:8000
echo 按 Ctrl+C 停止服务
echo.
start http://localhost:8000
python -m uvicorn main:app --host 0.0.0.0 --port 8000
