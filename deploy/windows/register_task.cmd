@echo off
rem Registers (or replaces) the Windows Task Scheduler job that runs one paper-trading cycle every 30 minutes,
rem starting at the next :00 or :30. It runs only while you are logged in and the PC is awake.
rem Stop it:    schtasks /change /tn "BTC_CLI\paper_run" /disable
rem Remove it:  schtasks /delete /tn "BTC_CLI\paper_run" /f
setlocal
for /f %%t in ('powershell -NoProfile -Command "$n=Get-Date; $m=if($n.Minute -lt 30){30}else{60}; $n.Date.AddHours($n.Hour).AddMinutes($m).ToString('HH:mm')"') do set START=%%t
rem Runs through wscript + run_hidden.vbs so no console window opens (closing one kills the cycle).
schtasks /create /f /tn "BTC_CLI\paper_run" /tr "wscript.exe \"%~dp0run_hidden.vbs\"" /sc minute /mo 30 /st %START%
echo First run at %START%, then every 30 minutes.
