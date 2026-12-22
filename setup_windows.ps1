# One-time setup on Windows (PowerShell).  Run from the project root:
#   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
$ErrorActionPreference = "Stop"
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\check_env.py
Write-Host "`nActivate later with:  .\.venv\Scripts\Activate.ps1"
