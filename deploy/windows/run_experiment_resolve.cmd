@echo off
rem Resolve pending paired-experiment shadow trades (idempotent, 0 Gemini calls).
rem Schedule once daily on Windows via Task Scheduler, e.g.:
rem   schtasks /create /tn "BTC_CLI\experiment_resolve" /tr "cmd /c \"%cd%\deploy\windows\run_experiment_resolve.cmd\"" /sc daily /st 00:05
setlocal
chcp 65001 >nul 2>&1
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8:replace
cd /d "%~dp0..\.."
if not exist logs mkdir logs
echo ===== %DATE% %TIME% (experiment resolve) ===== >> logs\scheduler.log
"%USERPROFILE%\.local\bin\uv.exe" run app.py experiment resolve >> logs\scheduler.log 2>&1
echo exit code %ERRORLEVEL% >> logs\scheduler.log
