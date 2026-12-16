@echo off
setlocal
title file2video
cd /d "%~dp0"

echo ============================================
echo   file2video - setup and launch
echo ============================================
echo.

rem ---------- 1. Python ----------
set "PY="
py -3 --version >nul 2>&1 && set "PY=py -3"
if not defined PY (
    python --version >nul 2>&1 && set "PY=python"
)
if defined PY goto have_python

echo [!] Python 3 was not found.
where winget >nul 2>&1
if errorlevel 1 goto manual_python
echo     Installing Python 3.12 with winget...
winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
echo.
echo [i] Python was installed. Windows needs a fresh window to see it.
echo     Close this window and double-click start.bat again.
pause
exit /b 0

:manual_python
echo     Install it from https://www.python.org/downloads/
echo     (tick "Add python.exe to PATH"), then run start.bat again.
pause
exit /b 1

:have_python
echo [ok] Python found:
%PY% --version

rem ---------- 2. ffmpeg ----------
where ffmpeg >nul 2>&1
if errorlevel 1 goto no_ffmpeg
where ffprobe >nul 2>&1
if errorlevel 1 goto no_ffmpeg
echo [ok] ffmpeg found
goto have_ffmpeg

:no_ffmpeg
echo [!] ffmpeg was not found.
where winget >nul 2>&1
if errorlevel 1 goto manual_ffmpeg
echo     Installing ffmpeg with winget...
winget install -e --id Gyan.FFmpeg --accept-package-agreements --accept-source-agreements
echo.
echo [i] ffmpeg was installed. Windows needs a fresh window to see it.
echo     Close this window and double-click start.bat again.
pause
exit /b 0

:manual_ffmpeg
echo     Download a build from https://www.gyan.dev/ffmpeg/builds/
echo     and add its "bin" folder to your PATH, then run start.bat again.
pause
exit /b 1

:have_ffmpeg

rem ---------- 3. virtual environment + packages ----------
if exist ".venv\Scripts\python.exe" goto have_venv
echo [..] Creating virtual environment...
%PY% -m venv .venv
if errorlevel 1 (
    echo [x] Could not create the virtual environment.
    pause
    exit /b 1
)

:have_venv
if exist ".venv\.deps_installed" goto have_deps
echo [..] Installing Python packages (first run only)...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
    echo [x] Package installation failed. Check your internet connection.
    pause
    exit /b 1
)
echo done> ".venv\.deps_installed"

:have_deps
echo [ok] Packages ready

rem ---------- 4. launch ----------
echo.
echo Starting file2video at http://127.0.0.1:5000
echo Leave this window open while you use it. Press Ctrl+C to stop.
echo.
start "" /b cmd /c "timeout /t 3 /nobreak >nul & start http://127.0.0.1:5000"
".venv\Scripts\python.exe" backend\app.py

echo.
echo Server stopped.
pause
