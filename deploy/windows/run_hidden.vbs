' Starts run_cycle.cmd with no console window (window style 0) and waits for it to finish.
' A visible window could be closed by accident, which kills the cycle (Ctrl+C), as on 2026-12-04 12:00.
Set fso = CreateObject("Scripting.FileSystemObject")
here = fso.GetParentFolderName(WScript.ScriptFullName)
CreateObject("WScript.Shell").Run """" & here & "\run_cycle.cmd""", 0, True
