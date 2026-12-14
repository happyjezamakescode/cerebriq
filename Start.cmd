@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run Install.cmd once first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m cortexlocal_demo %*
if errorlevel 1 pause
