#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"
export PRIMARY_KIND="${PRIMARY_KIND:-tfidf}"
export PRIMARY_PATH="${PRIMARY_PATH:-models/tfidf_directional.joblib}"
export FALLBACK_KIND="${FALLBACK_KIND:-heuristic}"
export ADMIN_TOKEN="${ADMIN_TOKEN:-demo-admin}"
exec python -m uvicorn pairsense.app:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1
