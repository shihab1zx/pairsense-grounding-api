# PairSense — Operations Runbook

Everything an on-call engineer needs for the bonus deployment. Commands assume
the repository root; the Compose path is the demo, the Kubernetes path is the
production topology.

---

## 1. Deploy

### 1.1 Demo VM (Docker Compose)

```bash
# on the VM (Ubuntu 24.04, created with deploy/vm/cloud-init.yaml)
cd /opt/pairsense
cp deploy/vm/.env.prod.example .env.prod
$EDITOR .env.prod            # DOMAIN, API_KEYS, ADMIN_TOKEN, REDIS_PASSWORD, GRAFANA_PASSWORD
sudo bash deploy/vm/bootstrap.sh
```

`bootstrap.sh` builds and runs the CPU image for the default configuration:

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
```

With `PRIMARY_KIND=deberta` it builds `Dockerfile.gpu`, sets the image tag to
`*-gpu`, and starts Compose with `--no-build` (the CPU Dockerfile has no torch).
It waits 60 s for `/readyz` and exits non-zero with the API logs on failure.

Verify:

```bash
curl -fsS https://$DOMAIN/healthz | jq
curl -fsS https://$DOMAIN/readyz  | jq
curl -fsS https://$DOMAIN/version | jq '.tiers'
```

### 1.2 Kubernetes

Build and push the image (CI does this on `main`), then set that image in
`deploy/k8s/10-deployment.yaml`:

```bash
docker build -t "$REGISTRY/pairsense-api:1.0.0" .
docker push "$REGISTRY/pairsense-api:1.0.0"
```

```bash
kubectl apply -f deploy/k8s/00-namespace-config.yaml
kubectl apply -f deploy/k8s/10-deployment.yaml
kubectl apply -f deploy/k8s/20-hpa.yaml
kubectl apply -f deploy/k8s/30-ingress.yaml
kubectl apply -f deploy/k8s/40-networkpolicy.yaml
kubectl apply -f deploy/k8s/50-servicemonitor.yaml
kubectl -n pairsense rollout status deploy/pairsense-api
```

GPU pool (optional, real DeBERTa):

```bash
kubectl -n pairsense patch deployment pairsense-api --type=strategic \
  -p "$(cat deploy/k8s/gpu-patch.yaml)"
```

### 1.3 Model artifact

The repository ships `models/tfidf_directional.joblib` and sets
`PRIMARY_KIND=tfidf` so the default configuration starts without a GPU. For the
GPU configuration:

1. Copy the Colab checkpoint `full/runs/deberta_cons_l1.0/seed42/model/` to
   `models/deberta_cons_l1.0/` (config, weights, tokenizer, `sentencepiece.bpe.model`).
2. Set `PRIMARY_KIND=deberta`, `PRIMARY_PATH=models/deberta_cons_l1.0`,
   `FALLBACK_KIND=tfidf`, `FALLBACK_PATH=models/tfidf_directional.joblib`.
3. Re-run `sudo bash deploy/vm/bootstrap.sh` (it builds `Dockerfile.gpu`) or
   build/push the GPU image for Kubernetes. `/version` must list `deberta`,
   `tfidf` and `heuristic`; if the primary failed, it reports the load error and
   `primary_loaded=false`.

The latest research selection, `ens_nli_llm`, is not a serving profile in this
package. The supplied results archive contains no model weights, and the API
does not load the Qwen + DeBERTa ensemble. Export and package its weights, add
and validate an inference profile, then repeat capacity and fallback tests
before claiming that the public service runs the latest research model.

### 1.4 GitHub Codespaces (free demo used for the measured cloud run)

The bonus demo was deployed on a **2-core / 8 GB GitHub Codespace** in West
Europe, running the same CPU Docker image as the Compose path, with a free
Cloudflare Quick Tunnel for HTTPS. It needs no cloud account, card or paid plan;
it consumes the personal Codespaces quota (120 core-hours/month at the time of
writing). It is a temporary demo, not a production host.

```bash
# one-time browser device authorization
gh auth refresh -h github.com -s codespace

# create the 2-core workspace (4 h idle stop, 24 h retention backstop)
gh codespace create -R shihab1zx/pairsense-grounding-api -b main \
  -m basicLinux32gb --idle-timeout 4h --retention-period 24h \
  --default-permissions -d pairsense-demo

NAME=$(gh codespace list --json name \
  -q '.[] | select(.name|startswith("pairsense-demo")) | .name' | head -1)
```

Create a local `.env.demo` with `API_KEYS`, `ADMIN_TOKEN`, `CACHE_ENABLED=false`,
and `RATE_LIMIT_PER_MIN=60000`; never commit it. Copy it and start the image:

```bash
gh codespace cp -c "$NAME" .env.demo remote:.pairsense.env
gh codespace ssh -c "$NAME" -- 'chmod 600 ~/.pairsense.env'
gh codespace ssh -c "$NAME" -- 'cd /workspaces/pairsense-grounding-api &&
  docker build -t pairsense/api:demo . &&
  docker rm -f pairsense-cloud 2>/dev/null || true;
  docker run -d --name pairsense-cloud --restart unless-stopped \
    --network host --env-file /home/codespace/.pairsense.env \
    pairsense/api:demo'
```

The direct GitHub port URL is
`https://<codespace-name>-8000.app.github.dev`; register it with
`gh codespace ports forward 8000:8000 -c "$NAME"` and
`gh codespace ports visibility 8000:public -c "$NAME"`. GitHub's public port
proxy rate-limits sustained traffic, so the measured run used a free Cloudflare
Quick Tunnel instead:

```bash
gh codespace ssh -c "$NAME" -- 'cd ~ &&
  curl -fsSL -o cloudflared \
  https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 &&
  chmod +x cloudflared &&
  nohup ./cloudflared tunnel --url http://127.0.0.1:8000 --no-autoupdate \
    > ~/cloudflared.log 2>&1 &'
gh codespace ssh -c "$NAME" -- \
  'sleep 8; grep -o "https://[-a-z0-9]*\.trycloudflare\.com" ~/cloudflared.log | head -1'
```

The URL is random and lives only while the tunnel and workspace are running.
For a reproducible local equivalent see
`deploy/codespaces/README.md`. The measured URL and results are in
`README.md` and `docs/DESIGN.md` §8.5.

---

## 2. Health and SLO checks

```bash
curl -s localhost:8000/healthz | jq
curl -s localhost:8000/readyz  | jq
curl -s localhost:8000/metrics | grep -E 'request_duration|model_tier|circuit_open|queue_depth'
```

| Signal | Healthy | Action if not |
|---|---|---|
| `/healthz` | `status: ok` | restart pod, check logs |
| `/readyz` | `200`, no `X-Model-Degraded` | if degraded, check primary artifact and `/admin/state` |
| p95 `request_duration` | ≤ 0.5 s | check queue depth, CPU, batch size |
| `model_tier_total{tier="tfidf"}` share (default profile) | > 90 % | inspect breaker and primary logs |
| `circuit_open` | all 0 | see §5 breaker recovery |
| `queue_depth` | < 128 | scale out or shed load |

Dashboard: Grafana → *PairSense Grounding API* (provisioned). Alerts:
`monitoring/alerts.yml`.

---

## 3. Common operations

### 3.1 Clear the cache

```bash
curl -X POST https://$DOMAIN/admin/cache/clear -H "X-Admin-Token: $ADMIN_TOKEN"
```

Use after a model rollback or when a bad artifact may have populated the cache.
The cache key includes `model_version` and the active model identity
(`PRIMARY_KIND`, loaded artifact and kill-switch state), so a model change
already isolates entries.

### 3.2 Disable the primary (kill switch)

```bash
curl -X POST https://$DOMAIN/admin/model \
  -H "X-Admin-Token: $ADMIN_TOKEN" -H 'content-type: application/json' \
  -d '{"primary_enabled": false}' | jq
```

This flushes the cache and routes this process's traffic to the fallback ladder.
Re-enable with `true`; recovery is immediate.

The toggle is **process-local**. In the two-replica Compose stack, send it to
each container, or run the drill with one replica as the measured evidence does.
See §4 for the single-replica drill.

### 3.3 Scale

```bash
# Compose: add API replicas only if CPU has headroom (single host)
docker compose up -d --scale api=2

# Kubernetes: HPA is CPU-based (60 % target, 2–8 replicas)
kubectl -n pairsense get hpa
kubectl -n pairsense scale deploy/pairsense-api --replicas=4
```

The service is stateless; scale horizontally. Keep one GPU pod per A10G.

---

## 4. Live demo and failure drill

### 4.1 One-command live demo (including the kill switch)

The latest issued free demo URL is
`https://statistics-technical-refinance-pcs.trycloudflare.com` (health, docs
and OpenAPI returned HTTP 200 on 2026-12-13). Quick Tunnel URLs are temporary;
after restarting the tunnel, read the new hostname from `~/cloudflared.log` and
replace `BASE_URL` below. The direct Codespaces fallback is
`https://pairsense-demo-7v5vvvw6qj6rfw6vr-8000.app.github.dev`. The public
inference key is `pairsense-demo-2026`; the admin token is private. For the full
demo, with the operator's admin token:

```bash
export BASE_URL="https://statistics-technical-refinance-pcs.trycloudflare.com"
export API_KEY="pairsense-demo-2026"   # public demo key, inference only
export ADMIN_TOKEN="<private ADMIN_TOKEN>"
python scripts/demo.py --base-url "$BASE_URL" \
  --api-key "$API_KEY" --admin-token "$ADMIN_TOKEN"
```

A public caller can use the same key for the inference endpoints:

```bash
curl -s "$BASE_URL/v1/nli" \
  -H "X-API-Key: $API_KEY" -H 'content-type: application/json' \
  -d '{"text1":"a man is playing a guitar","text2":"a man is playing an instrument"}'
```

It calls `/v1/nli`, `/v1/pairs` and `/v1/nli:batch`, disables the primary tier,
shows a `degraded=true` fallback response, re-enables the primary and prints the
tier counters. This is the live failure demo; the load-test version follows.

### 4.2 Failure drill (reproducible)

```bash
# 1. cache off, primary on
export CACHE_ENABLED=false
# 2. switch primary off and confirm the tier
curl -X POST localhost:8000/admin/model -H 'X-Admin-Token: demo-admin' \
  -H 'content-type: application/json' -d '{"primary_enabled": false}'
curl -s localhost:8000/v1/nli -H 'content-type: application/json' \
  -d '{"text1":"a man is playing a guitar","text2":"a man is playing an instrument"}' | jq '.model_tier,.degraded'
# 3. load with the fallback assertion
powershell -ExecutionPolicy Bypass -File loadtest/run_stages.ps1 \
  -Tag failure -Users "25,50,100" -Duration 30 -ExpectFallback
# 4. prove no primary predictions were served
curl -s localhost:8000/metrics | grep model_tier_total
# 5. recover
curl -X POST localhost:8000/admin/model -H 'X-Admin-Token: demo-admin' \
  -H 'content-type: application/json' -d '{"primary_enabled": true}'
```

Expected during the drill: zero Locust failures, `tier="heuristic"` only,
`fallback_total` increments, and `/readyz` returns 200 with
`X-Model-Degraded: 1`. After step 5 it returns `status: ok` again.

The deployed cloud drill is reproducible from the repository's Actions tab
without exposing either token in logs. Store `PAIRSENSE_API_KEY` and
`PAIRSENSE_ADMIN_TOKEN` as repository secrets, then dispatch:

```bash
gh workflow run loadtest-cloud.yml \
  -R shihab1zx/pairsense-grounding-api -f mode=failure \
  -f host=https://<public-demo-url> \
  -f users='10 20 30 50 75 100' -f duration=45 -f tag=cloud
```

The workflow disables the primary, checks a degraded response, runs Locust with
`EXPECT_FALLBACK=1`, asserts that the primary metric did not move and that the
heuristic metric did, and restores the primary in an `always()` recovery step.

Measured cloud drill (`49054281653`): 25/50/100/200/300 users, 45 s each,
**106,971 fallback pairs, 0 primary predictions, 0 failed requests**, and at
300 users **467.5 req/s, p95 320 ms, p99 410 ms**. The workflow recorded
`tfidf` delta 0, `heuristic` delta +106,971, `x-model-degraded: 1`, and restored
the primary. Raw CSVs are in `evidence/loadtest/cloud_failure/`; the counter
excerpt is `evidence/cloud/failure_verification.txt`.

The Compose production overlay runs two API replicas, and `/admin/model` is
process-local. The cloud drill used one container, so the toggle reached the
whole live service. For a multi-replica public drill, either scale the API to
one replica before the test:

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --scale api=1
```

or repeat the toggle inside every container returned by
`docker compose ps -q api`. The local drill above uses the single-process local
service; the cloud drill uses the single live container.

---

## 5. Incident checklist

1. **Confirm scope:** `/healthz`, `/readyz`, error rate, p95, breaker state.
2. **Stop the bleeding:** if the primary is bad, use the kill switch; if the
   queue is saturated, scale out or enable rate limiting.
3. **Check the last change:** image tag, model version, config diff.
4. **Roll back:** `kubectl rollout undo deploy/pairsense-api` or re-point the
   Compose image tag; clear the cache if the model version did not change.
5. **Verify:** `/version`, a known pair, p95 back under 500 ms.
6. **Write it down:** incident id, timeline, customer impact, follow-up owner.

### 5.1 Breaker is open

```bash
curl -s localhost:8000/admin/state -H "X-Admin-Token: $ADMIN_TOKEN" | jq
```

- If the primary is healthy again, wait for the 30 s cooldown; the half-open
  probe closes it on success.
- If it keeps opening, disable the primary and investigate the artifact, GPU
  memory, or input length distribution.

### 5.2 Redis is down

The service logs `Redis unavailable; using in-process LRU` and keeps serving.
Restore Redis, then clear the cache to avoid mixed generations:

```bash
docker compose restart redis
curl -X POST localhost:8000/admin/cache/clear -H "X-Admin-Token: $ADMIN_TOKEN"
```

---

## 6. Cost guardrails and teardown

Set these **before** deploying:

- AWS Budgets: $20 actual, $10 forecast, hard cap $50.
- Tag every resource `project=pairsense`, `env=demo`.
- Use spot for the GPU; stop (not just exit) the instance when idle.

Teardown:

```bash
# VM
docker compose -f docker-compose.yml -f docker-compose.prod.yml down -v
# then terminate the instance and release the elastic IP

# Kubernetes
kubectl delete namespace pairsense

# GitHub Codespaces demo (compute + storage)
NAME=$(gh codespace list --json name \
  -q '.[] | select(.name|startswith("pairsense-demo")) | .name' | head -1)
gh codespace stop -c "$NAME"
gh codespace delete -c "$NAME"
```

Check the console for orphaned EBS volumes, elastic IPs and NAT gateways; these
are the usual post-demo leaks. The Codespaces stop releases compute; deletion
removes storage and the tunnel processes. If you only stop it,
`--retention-period 24h` is the backstop that deletes it automatically.

---

## 7. Useful one-liners

```bash
# 10 quick requests and a latency summary
for i in $(seq 10); do
  curl -s -o /dev/null -w '%{time_total}\n' -X POST localhost:8000/v1/nli \
    -H 'content-type: application/json' \
    -d '{"text1":"a man is playing a guitar","text2":"a man is playing an instrument"}'
done | awk '{s+=$1; if($1>m)m=$1} END {printf "avg=%.3fs max=%.3fs\n", s/NR, m}'

# current tier mix
curl -s localhost:8000/metrics | grep '^pairsense_model_tier_total'

# tail structured logs
docker compose logs -f api | jq -c 'select(.level!="INFO")'
```
