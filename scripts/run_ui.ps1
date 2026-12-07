param([int]$Port = 8501)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$pythonPath = Join-Path $projectRoot '.venv-ui/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Missing .venv-ui. Run scripts/setup_ui.ps1 first.' }
Push-Location $projectRoot
try {
    & $pythonPath -m streamlit run app.py --server.address 127.0.0.1 --server.port $Port --server.headless true --browser.gatherUsageStats false
    if ($LASTEXITCODE -ne 0) { throw 'UI stopped with an error.' }
} finally {
    Pop-Location
}
