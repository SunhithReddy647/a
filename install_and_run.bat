@echo off
setlocal enabledelayedexpansion
title AeroVision AI - Automated Installer ^& Launcher
cd /d "%~dp0"

echo ===============================================================================
echo             AEROVISION AI - AUTOMATED CLIENT INSTALLER ^& LAUNCHER
echo ===============================================================================
echo.

set "PYTHON_EXE="

:: -----------------------------------------------------------------------------
:: Step 1: Detect or Install Compatible Python (3.8 - 3.12)
:: -----------------------------------------------------------------------------
echo [1/4] Checking Python environment...

python -c "import sys; sys.exit(0 if sys.version_info[0]==3 and 8<=sys.version_info[1]<=12 else 1)" 2>nul
if %errorlevel% equ 0 (
    set "PYTHON_EXE=python"
    goto :PYTHON_READY
)

py -3 -c "import sys; sys.exit(0 if sys.version_info[0]==3 and 8<=sys.version_info[1]<=12 else 1)" 2>nul
if %errorlevel% equ 0 (
    set "PYTHON_EXE=py -3"
    goto :PYTHON_READY
)

:: Check common default installation paths
if exist "%LocalAppData%\Programs\Python\Python310\python.exe" (
    set "PYTHON_EXE=%LocalAppData%\Programs\Python\Python310\python.exe"
    goto :PYTHON_READY
)
if exist "%LocalAppData%\Programs\Python\Python311\python.exe" (
    set "PYTHON_EXE=%LocalAppData%\Programs\Python\Python311\python.exe"
    goto :PYTHON_READY
)
if exist "C:\Python310\python.exe" (
    set "PYTHON_EXE=C:\Python310\python.exe"
    goto :PYTHON_READY
)
if exist "C:\Python311\python.exe" (
    set "PYTHON_EXE=C:\Python311\python.exe"
    goto :PYTHON_READY
)

:: If not found, download and silently install Python 3.10.11 (64-bit)
echo.
echo [!] Compatible Python not detected.
echo [!] Automatically downloading official Python 3.10.11 (64-bit) from python.org...
echo [!] Please wait, this takes approximately 1 minute...
echo.

powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; $wc = New-Object System.Net.WebClient; $wc.DownloadFile('https://www.python.org/ftp/python/3.10.11/python-3.10.11-amd64.exe', '$env:TEMP\python_installer.exe')"

if not exist "%TEMP%\python_installer.exe" (
    echo [ERROR] Failed to download Python. Please check your internet connection.
    pause
    exit /b 1
)

echo [!] Installing Python 3.10 silently...
"%TEMP%\python_installer.exe" /quiet InstallAllUsers=0 PrependPath=1 Include_pip=1 Include_test=0 Shortcuts=0
del /f /q "%TEMP%\python_installer.exe" 2>nul

:: Re-check user install directory
if exist "%LocalAppData%\Programs\Python\Python310\python.exe" (
    set "PYTHON_EXE=%LocalAppData%\Programs\Python\Python310\python.exe"
    set "PATH=%LocalAppData%\Programs\Python\Python310;%LocalAppData%\Programs\Python\Python310\Scripts;!PATH!"
    goto :PYTHON_READY
)

python -c "import sys; sys.exit(0)" 2>nul
if %errorlevel% equ 0 (
    set "PYTHON_EXE=python"
    goto :PYTHON_READY
)

echo [ERROR] Python installation finished but could not locate python executable.
pause
exit /b 1

:PYTHON_READY
echo [OK] Using Python: !PYTHON_EXE!
!PYTHON_EXE! --version

:: -----------------------------------------------------------------------------
:: Step 2: Setup Isolated Virtual Environment (venv)
:: -----------------------------------------------------------------------------
echo.
echo [2/4] Verifying isolated virtual environment (venv)...

if not exist "venv\Scripts\python.exe" (
    echo [*] Creating fresh virtual environment in .\venv ...
    !PYTHON_EXE! -m venv venv
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

call "venv\Scripts\activate.bat"
if %errorlevel% neq 0 (
    echo [ERROR] Failed to activate virtual environment.
    pause
    exit /b 1
)
echo [OK] Virtual environment active.

:: -----------------------------------------------------------------------------
:: Step 3: Install Required Project Dependencies
:: -----------------------------------------------------------------------------
echo.
echo [3/4] Checking and installing required packages...

python -m pip install --upgrade pip setuptools wheel --quiet

if exist "requirements.txt" (
    echo [*] Installing dependencies from requirements.txt...
    pip install -r requirements.txt --quiet
) else (
    echo [*] Installing core packages...
    pip install Flask==2.3.3 Werkzeug==3.0.0 Pillow numpy matplotlib scikit-learn scipy reportlab psutil tqdm pandas torch torchvision --quiet
)

:: Verify core imports
python -c "import flask, torch, torchvision, PIL, reportlab; print('[OK] All core dependencies verified successfully.')" 2>nul
if %errorlevel% neq 0 (
    echo [!] Standard PyTorch wheel check failed. Installing CPU-optimized PyTorch...
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu --quiet
    python -c "import flask, torch, torchvision, PIL, reportlab; print('[OK] Core dependencies verified with CPU PyTorch.')"
)

:: -----------------------------------------------------------------------------
:: Step 4: Launch Web Platform & Open Browser
:: -----------------------------------------------------------------------------
echo.
echo [4/4] Launching AeroVision AI Platform...
echo ===============================================================================
echo  Platform URL: http://127.0.0.1:5000
echo  Press Ctrl+C in this window anytime to stop the server.
echo ===============================================================================
echo.

:: Automatically open browser once server starts
start "" cmd /c "timeout /t 3 /nobreak >nul & start http://127.0.0.1:5000"

:: Start Flask Application
python app.py

pause
