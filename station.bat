@echo off
title AI Station

echo.
echo  ========================================
echo   AI STATION - Starting up...
echo  ========================================
echo.

:: Start FastAPI backend in a new window
echo  [1/2] Starting backend (FastAPI)...
start "AI Station - Backend" cmd /k "cd /d %~dp0 && uvicorn main:app --port 8000 --reload"

:: Give backend a moment to boot before frontend
timeout /t 3 /nobreak > nul

:: Start Vite frontend in a new window
echo  [2/2] Starting frontend (Vite)...
start "AI Station - Frontend" cmd /k "cd /d %~dp0ui && npm run dev"

echo.
echo  ========================================
echo   Backend  : http://localhost:8000
echo   Frontend : http://localhost:5173
echo   API Docs : http://localhost:8000/docs
echo  ========================================
echo.
echo  Both servers running in separate windows.
echo  Close those windows to shut down.
echo.
pause