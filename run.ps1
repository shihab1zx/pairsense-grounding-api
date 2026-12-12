$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$env:PYTHONPATH = "$root\src"
if (-not $env:PRIMARY_KIND) { $env:PRIMARY_KIND = "tfidf" }
if (-not $env:PRIMARY_PATH) { $env:PRIMARY_PATH = "models/tfidf_directional.joblib" }
if (-not $env:FALLBACK_KIND) { $env:FALLBACK_KIND = "heuristic" }
if (-not $env:ADMIN_TOKEN) { $env:ADMIN_TOKEN = "demo-admin" }
Write-Host "Starting PairSense API on http://127.0.0.1:8000 (primary=$env:PRIMARY_KIND)" -ForegroundColor Cyan
python -m uvicorn pairsense.app:app --host 0.0.0.0 --port 8000 --workers 1
