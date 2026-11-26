# PromptLab - Windows setup + S0 pilot.
# Run from the folder that contains pyproject.toml:
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Continue"
Write-Host "== PromptLab setup ==" -ForegroundColor Cyan

# 1. Python (3.10+)
$pyExe = $null; $pyArgs = @()
& py -3 --version *> $null
if ($LASTEXITCODE -eq 0) { $pyExe = "py"; $pyArgs = @("-3") }
else {
    & python --version *> $null
    if ($LASTEXITCODE -eq 0) { $pyExe = "python" }
}
if (-not $pyExe) {
    Write-Host "Python not found. Install it with:  winget install -e --id Python.Python.3.12  then open a NEW PowerShell window and re-run." -ForegroundColor Yellow
    exit 1
}
& $pyExe @pyArgs -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)"
if ($LASTEXITCODE -ne 0) { Write-Host "Python 3.10 or newer is required." -ForegroundColor Yellow; exit 1 }

# 2. Ollama must be installed (one-time)
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Host "Ollama is not installed. Run:  winget install -e --id Ollama.Ollama   then open a NEW PowerShell window and re-run this script." -ForegroundColor Yellow
    exit 1
}

# 3. Virtual environment + install
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    & $pyExe @pyArgs -m venv .venv
    if ($LASTEXITCODE -ne 0) { Write-Host "venv creation failed" -ForegroundColor Red; exit 1 }
}
$venvPy = ".\.venv\Scripts\python.exe"
& $venvPy -m pip install --upgrade pip --quiet
& $venvPy -m pip install -e ".[dev]" --quiet
if ($LASTEXITCODE -ne 0) { Write-Host "pip install failed" -ForegroundColor Red; exit 1 }

# 4. Unit tests (fast, no model needed)
& $venvPy -m pytest -q
if ($LASTEXITCODE -ne 0) { Write-Host "Unit tests failed - send me the output above." -ForegroundColor Red; exit 1 }

# 5. Start Ollama if needed, pull the model, run the pilot, save pilot_output.txt
& $venvPy -m promptlab.cli bootstrap --model qwen2.5:3b
Write-Host "`nDone. Send me the file pilot_output.txt (in this folder)." -ForegroundColor Green
