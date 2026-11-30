$ErrorActionPreference = 'Stop'
$repoDir = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:PYTHONPATH = Join-Path $repoDir 'src'
Set-Location -LiteralPath $repoDir
python -m pytest tests/a4
