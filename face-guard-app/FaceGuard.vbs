' Face Guard launcher for users: starts the built app (app\out) with no terminal window.
' Uses ..\models and ..\engine-venv next to this folder unless FACEGUARD_MODELS_DIR / FACEGUARD_PYTHON are set.
' Build once with: cd app && npx -y pnpm@10 build
' Pass --dev-tools to show the deepfake check screen (demo / development).
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
here = fso.GetParentFolderName(WScript.ScriptFullName)
root = fso.GetParentFolderName(here)
Set env = sh.Environment("Process")
If env("FACEGUARD_MODELS_DIR") = "" Then env("FACEGUARD_MODELS_DIR") = root & "\models"
If env("FACEGUARD_PYTHON") = "" Then env("FACEGUARD_PYTHON") = root & "\engine-venv\Scripts\python.exe"
If WScript.Arguments.Count > 0 Then
  If WScript.Arguments(0) = "--dev-tools" Then env("FACEGUARD_DEV_TOOLS") = "1"
End If
sh.CurrentDirectory = here & "\app"
sh.Run """" & here & "\app\node_modules\electron\dist\electron.exe"" .", 1, False
