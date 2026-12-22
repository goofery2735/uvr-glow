' uvr-glow launcher - starts the app with no console window at all.
' Double-click this file (or run.bat) instead of calling python yourself.
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
base = fso.GetParentFolderName(WScript.ScriptFullName)

' One interpreter, no fallbacks. The venv next to this script is what
' requirements.txt installs into, so a missing one is a real problem worth
' saying out loud rather than silently launching some other Python.
python = base & "\.venv\Scripts\pythonw.exe"
If Not fso.FileExists(python) Then
    MsgBox "uvr-glow is not installed here." & vbCrLf & vbCrLf & _
           "Expected the virtual environment at:" & vbCrLf & _
           base & "\.venv\Scripts\pythonw.exe" & vbCrLf & vbCrLf & _
           "Run:  python -m venv .venv  then  .venv\Scripts\pip install -r requirements.txt", _
           vbExclamation, "uvr-glow"
    WScript.Quit 1
End If

sh.CurrentDirectory = base
sh.Run """" & python & """ """ & base & "\app.py""", 0, False
