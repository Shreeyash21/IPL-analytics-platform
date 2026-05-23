@echo off
cd /d "%~dp0\.."
set PYTHONPATH=src
python -m uvicorn ipl_ai_platform.api:app --host 127.0.0.1 --port 8000 --reload
