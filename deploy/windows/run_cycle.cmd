@echo off
rem One paper-trading cycle (both strategies), started by Windows Task Scheduler every 30 minutes.
rem Register:   deploy\windows\register_task.cmd
rem Output goes to logs\scheduler.log (git-ignored). run.lock stops two cycles from overlapping.
setlocal
chcp 65001 >nul 2>&1
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8:replace
cd /d "%~dp0..\.."
if not exist logs mkdir logs
echo ===== %DATE% %TIME% ===== >> logs\scheduler.log
"%USERPROFILE%\.local\bin\uv.exe" run app.py run >> logs\scheduler.log 2>&1
echo exit code %ERRORLEVEL% >> logs\scheduler.log
