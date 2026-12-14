@echo off
setlocal
call "%~dp0..\run.cmd" M2 %*
set "code=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %code%
