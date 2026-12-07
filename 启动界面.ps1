$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'project/scripts/run_ui.ps1') @args
