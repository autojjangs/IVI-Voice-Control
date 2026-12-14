@echo off
setlocal
set "SERVER="
where.exe llama-server.exe >nul 2>&1
if not errorlevel 1 set "SERVER=llama-server.exe"
if defined SERVER goto ready
where.exe llama.exe >nul 2>&1
if not errorlevel 1 set "SERVER=llama.exe serve"
if defined SERVER goto ready
echo Install llama.cpp first: winget install llama.cpp
echo Then reopen PowerShell and try again.
pause
exit /b 1
:ready
echo Starting EXAONE on http://127.0.0.1:8091 using two CPU inference threads.
echo Keep this window open. The first run downloads the model from Hugging Face.
%SERVER% -hf LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF:Q4_K_M --alias EXAONE-4.0-1.2B-Q4_K_M --host 127.0.0.1 --port 8091 --device none -ngl 0 -t 2 -tb 2 -c 8192 -np 1 --jinja --reasoning off
if errorlevel 1 (
  echo Server failed. Check llama.cpp version, network access and port 8091.
  pause
  exit /b 1
)
