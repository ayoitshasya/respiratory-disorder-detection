# Start the PulmoScan server on Windows (creates the virtual environment on first run).
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here
if (-not (Test-Path .venv)) {
    python -m venv .venv
    .\.venv\Scripts\python -m pip install --upgrade pip
    .\.venv\Scripts\pip install -r requirements-server.txt
}
$dist = Join-Path $here "..\..\..\respiratory-dashboard\frontend\dist\index.html"
if (-not (Test-Path $dist)) {
    Push-Location (Join-Path $here "..\..\..\respiratory-dashboard\frontend")
    npm install --no-audit --no-fund
    npm run build
    Pop-Location
}
.\.venv\Scripts\python run_server.py
