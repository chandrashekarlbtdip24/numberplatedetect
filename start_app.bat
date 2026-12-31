@echo off
setlocal
cd /d "%~dp0"
set "TORCH_HOME=%~dp0.cache\torch"
set "YOLO_CONFIG_DIR=%~dp0.cache\ultralytics"
set "MPLCONFIGDIR=%~dp0.cache\matplotlib"
set "TMP=%~dp0.cache\tmp"
set "TEMP=%~dp0.cache\tmp"
echo Starting ANPR Vision Web App at http://127.0.0.1:8000 ...
"%~dp0.venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8000
pause
