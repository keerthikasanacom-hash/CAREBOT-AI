@echo off
REM Starts the CareBot backend (FastAPI :8000) and frontend (Vite :5173), then opens the app.
set "ROOT=%~dp0"

start "CareBot Backend" cmd /k "cd /d "%ROOT%backend" && venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000"
start "CareBot Frontend" cmd /k "cd /d "%ROOT%frontend" && npm run dev"

REM Give the dev servers a few seconds to come up before opening the browser
timeout /t 6 /nobreak >nul
start "" http://localhost:5173
