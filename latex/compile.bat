@echo off
setlocal enabledelayedexpansion

echo ======================================================================
echo    IEEE Conference Paper Automated Compilation Script
echo ======================================================================

where pdflatex >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [ERROR] pdflatex was not found in your PATH.
    echo Please install MiKTeX or TeX Live:
    echo   - MiKTeX: https://miktex.org/download
    echo   - TeX Live: https://www.tug.org/texlive/
    echo.
    echo Alternatively, upload this entire 'latex' folder directly to Overleaf (https://www.overleaf.com)
    echo as a new project to compile instantly in the cloud.
    pause
    exit /b 1
)

echo [1/4] Running Pass 1: pdflatex main.tex...
pdflatex -interaction=nonstopmode -synctex=1 main.tex >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [WARNING] First pass completed with minor warnings. Checking aux...
)

echo [2/4] Running BibTeX: bibtex main...
bibtex main
if %ERRORLEVEL% neq 0 (
    echo [ERROR] BibTeX encountered an error. Check main.blg for details.
    pause
    exit /b 1
)

echo [3/4] Running Pass 2: pdflatex main.tex (resolving references)...
pdflatex -interaction=nonstopmode -synctex=1 main.tex >nul 2>&1

echo [4/4] Running Pass 3: pdflatex main.tex (finalizing layout)...
pdflatex -interaction=nonstopmode -synctex=1 main.tex

if exist main.pdf (
    echo.
    echo ======================================================================
    echo [SUCCESS] main.pdf generated successfully!
    echo ======================================================================
    start main.pdf
) else (
    echo.
    echo [ERROR] main.pdf was not generated. Please inspect main.log for errors.
)

pause
