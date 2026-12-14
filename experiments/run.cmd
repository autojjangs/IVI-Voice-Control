@echo off
setlocal
set "PYTHONUTF8=1"
set "PY=%LOCALAPPDATA%\DriveScript\embedding-venv\Scripts\python.exe"
if exist "%PY%" goto venv
where.exe python.exe >nul 2>&1
if not errorlevel 1 goto python
py -3 -u "%~dp0run.py" %*
exit /b %ERRORLEVEL%
:python
python.exe -u "%~dp0run.py" %*
exit /b %ERRORLEVEL%
:venv
"%PY%" -u "%~dp0run.py" %*
exit /b %ERRORLEVEL%
