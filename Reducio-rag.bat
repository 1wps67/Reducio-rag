@echo off
chcp 65001 >nul
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*
if %ERRORLEVEL% neq 0 (
    echo.
    echo 启动失败（退出码 %ERRORLEVEL%），按任意键关闭窗口...
    pause >nul
)
