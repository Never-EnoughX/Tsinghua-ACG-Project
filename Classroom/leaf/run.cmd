@echo off
setlocal
chcp 65001 >nul
set "PY=python"
if exist "%LOCALAPPDATA%\NaiwaACG\runtime\Scripts\python.exe" set "PY=%LOCALAPPDATA%\NaiwaACG\runtime\Scripts\python.exe"
if exist "%~dp0..\..\.venv\Scripts\python.exe" set "PY=%~dp0..\..\.venv\Scripts\python.exe"
if defined VIRTUAL_ENV set "PY=%VIRTUAL_ENV%\Scripts\python.exe"
"%PY%" -B -X utf8 "%~dp0leaf_load.py" %*
if errorlevel 1 (
    echo Check the active Python environment and Classroom/README.md.
    if "%~1"=="" pause
    exit /b 1
)
