@echo off
title RanSMAP - Ransomware Detection Server
cd /d "%~dp0"

echo ===================================================
echo     RanSMAP - Behavioral Ransomware Detector
echo     1D-CNN + Stacked LSTM Deep Learning Service
echo ===================================================
echo.

set "VENV_PY="
if defined RANSMAP_VENV if exist "%RANSMAP_VENV%\Scripts\python.exe" set "VENV_PY=%RANSMAP_VENV%\Scripts\python.exe"
if not defined VENV_PY if defined RANSMAP_VENV if exist "%RANSMAP_VENV%\python.exe" set "VENV_PY=%RANSMAP_VENV%\python.exe"
if not defined VENV_PY if exist "%~dp0.venv\Scripts\python.exe" set "VENV_PY=%~dp0.venv\Scripts\python.exe"
if not defined VENV_PY if exist "%USERPROFILE%\anaconda3\envs\ransmap311\python.exe" set "VENV_PY=%USERPROFILE%\anaconda3\envs\ransmap311\python.exe"
if not defined VENV_PY if exist "%USERPROFILE%\miniconda3\envs\ransmap311\python.exe" set "VENV_PY=%USERPROFILE%\miniconda3\envs\ransmap311\python.exe"
if not defined VENV_PY if exist "%LOCALAPPDATA%\anaconda3\envs\ransmap311\python.exe" set "VENV_PY=%LOCALAPPDATA%\anaconda3\envs\ransmap311\python.exe"
if not defined VENV_PY if exist "%LOCALAPPDATA%\miniconda3\envs\ransmap311\python.exe" set "VENV_PY=%LOCALAPPDATA%\miniconda3\envs\ransmap311\python.exe"

if not defined VENV_PY (
    echo [ERROR] Python environment not found.
    echo.
    echo Use the existing ransmap311 environment, or create one with Python 3.11:
    echo     conda create -n ransmap311 python=3.11 -y
    echo     conda run -n ransmap311 pip install -r requirements.txt
    echo.
    echo A plain venv also works:
    echo     py -3.11 -m venv .venv
    echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo.
    echo If the project path is long, create the venv at a shorter path and set
    echo RANSMAP_VENV to that directory before running this file.
    pause
    exit /b 1
)

echo Starting Uvicorn backend server...
echo.
echo Open your web browser at: http://127.0.0.1:8000
echo (Press CTRL+C in this window to stop the server)
echo ===================================================
echo.

"%VENV_PY%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause
