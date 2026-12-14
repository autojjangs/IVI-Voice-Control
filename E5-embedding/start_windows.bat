@echo off
cd /d "%~dp0"
if exist "%LOCALAPPDATA%\DriveScript\embedding-venv\Scripts\python.exe" (
  "%LOCALAPPDATA%\DriveScript\embedding-venv\Scripts\python.exe" server.py 8765 --open --expanded
  pause
  exit /b
)
where py >nul 2>nul
if %errorlevel% equ 0 (
  py -3 server.py 8765 --open --expanded
) else (
  python server.py 8765 --open --expanded
)
pause
