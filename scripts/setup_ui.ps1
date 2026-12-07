$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
Push-Location $projectRoot
try {
    $uiPython = Join-Path $projectRoot '.venv-ui/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $uiPython)) {
        $trainingPython = Join-Path $projectRoot '.venv/Scripts/python.exe'
        if (Test-Path -LiteralPath $trainingPython) { & $trainingPython -m venv .venv-ui } else { & py -3.12 -m venv .venv-ui }
        if ($LASTEXITCODE -ne 0) { throw 'Could not create Python 3.12 UI environment.' }
    }
    & $uiPython -m pip install -r configs/requirements/requirements-ui.lock.txt
    if ($LASTEXITCODE -ne 0) { throw 'Could not install UI dependencies.' }
    Write-Host 'UI environment ready. Run .\scripts\run_ui.ps1'
} finally {
    Pop-Location
}
