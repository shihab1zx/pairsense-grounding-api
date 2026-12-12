#!/usr/bin/env bash
# Same ladder as run_stages.ps1, for Linux/macOS/CI.
set -euo pipefail
cd "$(dirname "$0")/.."

TAG="${TAG:-capacity}"
HOST="${HOST:-http://127.0.0.1:8000}"
DURATION="${DURATION:-40}"
USERS="${USERS:-10 25 50 100 200 400}"
EVIDENCE="${EVIDENCE:-evidence/loadtest}"
export EXPECT_FALLBACK="${EXPECT_FALLBACK:-0}"
mkdir -p "$EVIDENCE"

for u in $USERS; do
  spawn=$(( (u + 9) / 10 ))
  echo "=== $TAG: $u users (spawn $spawn/s, ${DURATION}s) ==="
  locust -f loadtest/locustfile.py --headless --host "$HOST" \
    --users "$u" --spawn-rate "$spawn" --run-time "${DURATION}s" \
    --csv "$EVIDENCE/${TAG}_u${u}" --csv-full-history --only-summary --exit-code-on-error 0 || true
done
echo "raw evidence: $EVIDENCE"
