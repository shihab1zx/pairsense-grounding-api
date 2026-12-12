#!/usr/bin/env bash
# One-command deployment on a fresh Ubuntu VM (run from the repo root).
#   sudo bash deploy/vm/bootstrap.sh
# Requires .env.prod (copy .env.prod.example) with DOMAIN, API_KEYS,
# ADMIN_TOKEN, REDIS_PASSWORD, GRAFANA_PASSWORD.
set -euo pipefail
cd "$(dirname "$0")/../.."

if [[ ! -f .env.prod ]]; then
  echo "ERROR: .env.prod not found. Copy deploy/vm/.env.prod.example to .env.prod and fill it in." >&2
  exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "Installing Docker ..."
  curl -fsSL https://get.docker.com | sh
  systemctl enable --now docker
fi

cp .env.prod .env
chmod 600 .env
DOMAIN_VALUE="$(sed -n 's/^DOMAIN=//p' .env.prod | tail -n1 | tr -d '\r')"
PRIMARY_KIND_VALUE="$(sed -n 's/^PRIMARY_KIND=//p' .env.prod | tail -n1 | tr -d '\r')"
PRIMARY_KIND_VALUE="${PRIMARY_KIND_VALUE:-tfidf}"
IMAGE_VALUE="$(sed -n 's/^IMAGE=//p' .env.prod | tail -n1 | tr -d '\r')"
IMAGE_VALUE="${IMAGE_VALUE:-pairsense/api:1.0.0}"

echo "Starting PairSense (2 API replicas + Redis + Caddy + monitoring) ..."
if [[ "$PRIMARY_KIND_VALUE" == "deberta" ]]; then
  # The CPU image does not contain torch/transformers. Build the GPU image and
  # run Compose without rebuilding the CPU Dockerfile over it.
  GPU_IMAGE="${IMAGE_VALUE%-gpu}-gpu"
  echo "PRIMARY_KIND=deberta -> building Dockerfile.gpu as ${GPU_IMAGE}"
  docker build -f Dockerfile.gpu -t "$GPU_IMAGE" .
  export IMAGE="$GPU_IMAGE"
  COMPOSE_UP=(up -d --no-build)
else
  export IMAGE="$IMAGE_VALUE"
  COMPOSE_UP=(up -d --build)
fi

docker compose -f docker-compose.yml -f docker-compose.prod.yml "${COMPOSE_UP[@]}"

echo "Waiting for the API to become ready ..."
READY=0
for _ in $(seq 1 30); do
  if docker compose exec -T api python -c \
    "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=2).status==200 else 1)" \
    >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 2
done

if [[ "$READY" != "1" ]]; then
  echo "ERROR: the API did not become ready within 60 seconds." >&2
  echo "Inspect the containers and API logs with:" >&2
  echo "  docker compose -f docker-compose.yml -f docker-compose.prod.yml ps" >&2
  echo "  docker compose -f docker-compose.yml -f docker-compose.prod.yml logs --tail=100 api" >&2
  docker compose -f docker-compose.yml -f docker-compose.prod.yml ps >&2 || true
  docker compose -f docker-compose.yml -f docker-compose.prod.yml logs --tail=100 api >&2 || true
  exit 1
fi

docker compose ps
echo
echo "API:      https://${DOMAIN_VALUE:-localhost}/version"
echo "Grafana:  https://${DOMAIN_VALUE:-localhost}/grafana  (admin / see .env.prod)"
echo "Tear down with: docker compose -f docker-compose.yml -f docker-compose.prod.yml down"
