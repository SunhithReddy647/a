@echo off
setlocal
cd /d "%~dp0"

echo ===============================================================================
echo              AEROVISION AI - WEB PLATFORM & RESEARCH WORKSPACE
echo ===============================================================================
echo.
echo Launching AeroVision AI on http://127.0.0.1:5000 ...
echo [INFO] Training is decoupled: Existing trained model checkpoints are loaded.
echo [INFO] Press Ctrl+C in this console to stop the server.
echo.

if exist "venv\Scripts\python.exe" (
    call venv\Scripts\activate.bat
    python app.py
) else (
    python app.py
)

pause
