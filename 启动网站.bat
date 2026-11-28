@echo off
rem Usage: double-click to start; Ctrl+C stops the server.
rem This launcher never reads API keys or sends model requests.
chcp 65001 >nul
set "PROJECT_ROOT=%~dp0"
cd /d "%PROJECT_ROOT%"
echo Starting Campus Guide...
echo Project: %PROJECT_ROOT%
if not exist ".venv\Scripts\python.exe" (
    echo [FAIL] Project Python is missing. Read the website user guide first.
    if /i "%~1"=="--check" exit /b 1
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -B -X utf8 scripts\start_server.py %*
set "EXIT_CODE=%ERRORLEVEL%"
echo.
if not "%EXIT_CODE%"=="0" echo Exit code: %EXIT_CODE%
if /i "%~1"=="--check" exit /b %EXIT_CODE%
echo Server stopped. Press any key to close this window.
pause
exit /b %EXIT_CODE%
