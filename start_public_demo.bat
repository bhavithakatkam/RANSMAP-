@echo off
title RanSMAP Public Expo Demo Server
cd /d "%~dp0"

echo ===================================================
echo   Starting RanSMAP Backend Server (Port 8000)...
echo ===================================================
set RANSMAP_RETRAIN_ENABLED=false

:: Start Uvicorn in a minimized background window
start "RanSMAP Backend" /min "C:\Users\Akhil Belide\AppData\Local\Programs\Python\Python311\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

echo Waiting 5 seconds for backend initialization...
timeout /t 5 /nobreak >nul

echo ===================================================
echo   Starting Cloudflare Public Tunnel...
echo ===================================================
echo.
echo Look for your public https://*.trycloudflare.com URL below:
echo.

"scratch\cloudflared.exe" tunnel --url http://127.0.0.1:8000
pause
