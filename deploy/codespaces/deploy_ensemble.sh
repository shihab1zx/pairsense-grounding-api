#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/codespace/pairsense-ensemble
WEIGHTS="$ROOT/weights"
cd "$ROOT"
mkdir -p "$WEIGHTS"
python3 -m zipfile -e /home/codespace/ens_plus_rl_weights.zip "$WEIGHTS"
test -f "$WEIGHTS/manifest.json"
docker build -f Dockerfile.ensemble -t pairsense/api:ensemble .
mkdir -p "$WEIGHTS/qwen_base"
docker run --rm -e HF_HUB_OFFLINE=0 -e HF_HUB_DISABLE_XET=1 -v "$WEIGHTS:/weights" pairsense/api:ensemble \
  python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-1.5B", local_dir="/weights/qwen_base", allow_patterns=["config.json","generation_config.json","model*.safetensors","tokenizer*.json","vocab.json","merges.txt","special_tokens_map.json","added_tokens.json"])'
docker run --rm -v "$WEIGHTS:/weights" pairsense/api:ensemble \
  python -c 'from pairsense.ensemble import EnsembleTier; from pathlib import Path; EnsembleTier(Path("/weights"))'

# Keep the previous container available for rollback.
previous=""
if docker inspect pairsense-ensemble >/dev/null 2>&1; then
  echo "A pairsense-ensemble container already exists. Deployment stopped before changing the running demo." >&2
  exit 1
fi
for name in pairsense-ui pairsense-cloud; do
  if [ "$(docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null || true)" = true ]; then
    previous="$name"
    break
  fi
done
if [ -n "$previous" ]; then docker stop "$previous"; fi
if docker run -d --name pairsense-ensemble --restart unless-stopped --network host \
    -v "$WEIGHTS:/weights:ro" pairsense/api:ensemble; then
  sleep 12
  if curl -fsS http://127.0.0.1:8000/readyz; then
    echo
    if curl -fsS --max-time 600 -H 'Content-Type: application/json' \
      -d '{"text1":"A dog runs.","text2":"An animal runs."}' http://127.0.0.1:8000/v1/pairs \
      | python3 -c 'import json,sys; r=json.load(sys.stdin); assert r["model"]=="ens-plus-rl-seed42" and not r["degraded"]'; then
      echo "Ensemble demo is ready on port 8000."
      exit 0
    fi
  fi
fi
docker logs --tail 50 pairsense-ensemble || true
docker stop pairsense-ensemble 2>/dev/null || true
docker rm pairsense-ensemble 2>/dev/null || true
if [ -n "$previous" ]; then docker start "$previous"; fi
echo "Deployment failed. Previous demo restored if available." >&2
exit 1
