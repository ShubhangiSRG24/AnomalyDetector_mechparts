@echo off
setlocal ENABLEDELAYEDEXPANSION
cd /d "%~dp0"

:: config
set "APPNAME=graph-monitor"
set "SCRIPT=graphreader_v1.py"

:: 1) fresh 64-bit venv (no admin, no global conflicts)
if not exist ".venv\Scripts\python.exe" (
  py -3-64 -m venv .venv || (echo [ERROR] Can't create venv & exit /b 1)
)

call .venv\Scripts\activate

:: 2) deps inside venv only
python -m pip install --upgrade pip
python -m pip install pyinstaller opencv-python numpy plyer

:: 3) build
pyinstaller --clean --noconfirm --onefile --name "%APPNAME%" ^
  --collect-all cv2 --collect-all numpy --collect-all plyer ^
  "%SCRIPT%"

if errorlevel 1 (
  echo [ERROR] PyInstaller build failed.
  exit /b 1
)

echo [OK] Built "%CD%\dist\%APPNAME%.exe"
pause
