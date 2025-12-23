@echo off
setlocal ENABLEEXTENSIONS
cd /d "%~dp0\.."

set "EXE=dist\graph-monitor.exe"
set "PY=app\graphreader_v1.py"

if exist "%EXE%" (
  "%EXE%" %*
  goto :eof
)

where py >nul 2>nul && ( py -3 "%PY%" %* ) && goto :eof
where python >nul 2>nul && ( python "%PY%" %* ) && goto :eof

echo [ERROR] Neither EXE nor Python available.
exit /b 1
