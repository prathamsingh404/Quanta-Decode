@echo off
cd /d "%~dp0.."
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m pytest -ra %*
) else (
    python -m pytest -ra %*
)
exit /b %errorlevel%
