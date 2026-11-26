# PromptLab - launch the Streamlit front end for this project folder.
# Run from the folder that contains pyproject.toml:
#   powershell -ExecutionPolicy Bypass -File scripts\ui.ps1
$ErrorActionPreference = "Stop"
if (-not (Test-Path ".\.venv\Scripts\promptlab.exe")) {
    Write-Host "No .venv found. Run scripts\setup.ps1 first." -ForegroundColor Yellow
    exit 1
}
& .\.venv\Scripts\python.exe -c "import streamlit" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing the UI extra (streamlit)..." -ForegroundColor Cyan
    & .\.venv\Scripts\python.exe -m pip install -e ".[ui]"
}
& .\.venv\Scripts\promptlab.exe ui
