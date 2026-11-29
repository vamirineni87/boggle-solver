@echo off
rem Run the server from the project's uv venv (Python 3.13). See requirements.txt for setup.
cd /d "%~dp0"
"E:\venvs\boggle\Scripts\python.exe" -m uvicorn app.server:app --host 0.0.0.0 --port 10001
