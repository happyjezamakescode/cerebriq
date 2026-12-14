@echo off
cd /d "%~dp0"
py -3 -m venv .venv
if errorlevel 1 goto error
".venv\Scripts\python.exe" -m pip install --editable ".[page]"
if errorlevel 1 goto error
echo Installation complete. Open Start.cmd.
pause
exit /b 0
:error
echo Installation failed. Check Python 3.10 or later and your Internet connection.
pause
exit /b 1
