@echo off
title Stop RanSMAP Demo
echo Stopping RanSMAP Uvicorn and Cloudflare Tunnel processes...
taskkill /f /im cloudflared.exe >nul 2>&1
taskkill /f /fi "WINDOWTITLE eq RanSMAP Backend*" >nul 2>&1
echo Done! RanSMAP demo processes stopped.
pause
