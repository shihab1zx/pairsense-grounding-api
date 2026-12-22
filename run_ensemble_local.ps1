param([int]$Port = 8002)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw 'Local Python environment is missing. See docs/LOCAL_ENSEMBLE.md.'
}

$env:PYTHONPATH = Join-Path $PSScriptRoot 'src'
$env:PAIRSENSE_ROOT = $PSScriptRoot
$env:PRIMARY_KIND = 'ensemble'
$env:PRIMARY_PATH = 'models/ens_plus_rl'
$env:FALLBACK_KIND = 'none'
$env:HEURISTIC_ENABLED = 'false'
$env:MODEL_VERSION = 'ens-plus-rl-seed42'
$env:MODEL_DEVICE = 'cpu'
$env:PAIR_DECODING = 'reversible_only'
$env:INFERENCE_BATCH_SIZE = '2'
$env:INFERENCE_WORKERS = '1'
$env:PRIMARY_TIMEOUT_MS = '600000'
$env:REQUEST_TIMEOUT_MS = '610000'
$env:CACHE_ENABLED = 'false'
$env:TORCH_NUM_THREADS = '4'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:USE_TF = '0'
$env:HF_HUB_OFFLINE = '1'

Write-Host "PairSense local demo: http://127.0.0.1:$Port/"
& $python -m uvicorn pairsense.app:app --host 127.0.0.1 --port $Port --workers 1
