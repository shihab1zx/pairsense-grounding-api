# Free GitHub Codespaces demo

This is the path used for the live public demo: a 2-core GitHub Codespace runs
the CPU Docker image, and a free Cloudflare Quick Tunnel (or the Codespaces
forwarded-port URL) provides HTTPS. It needs **no cloud account, card, or paid
plan**; it consumes the personal Codespaces quota (120 core-hours/month for a
free account at the time of writing).

## Codespaces deployment and endpoint status (checked 2026-12-19)

| | |
|---|---|
| Last checked Quick Tunnel URL | `recent-entry-jenny-maintenance.trycloudflare.com` (DNS did not resolve on 2026-12-19; no active public URL verified) |
| Direct Codespaces fallback | https://pairsense-demo-7v5vvvw6qj6rfw6vr-8000.app.github.dev |
| Workspace | `pairsense-demo-7v5vvvw6qj6rfw6vr`, `basicLinux32gb`, West Europe |
| Public demo key | `pairsense-demo-2026` (inference only; public, demo-only) |
| Image/runtime | `pairsense/api:cloud`, Python 3.12-slim, TF-IDF -> heuristic, cache off |
| External capacity | **300 users max sustained, 406.7 req/s, p95 470 ms, 0.07 % errors** |
| External fallback drill | **300 users, 467.5 req/s, p95 320 ms, 0 errors, 106,971 heuristic pairs** |
| Raw evidence | `evidence/loadtest/cloud_capacity/`, `evidence/loadtest/cloud_failure/`, `evidence/cloud/` |

The public key is deliberately not the admin token: callers can run inference,
but only the operator can use the kill switch. The 300-user capacity and failure
measurements are historical runs captured on the previous tunnel. They remain
valid for that captured run but do not prove a current endpoint exists. On
2026-12-19 the latest shared Quick Tunnel hostname did not resolve; a new
Codespace and tunnel must be started before sharing a public demo URL. The local
service check and current external endpoint status are recorded in
`evidence/cloud/current_endpoint_check.txt`.

> **Scope:** this is a temporary demo, not the production topology. The
> Codespace is a development machine, the Quick Tunnel URL changes when the
> tunnel restarts, and neither has an uptime SLA. Use `deploy/vm/` or
> `deploy/k8s/` for the production design.

The project root `/` serves the interactive PairSense web UI; `/docs` keeps the
Swagger/OpenAPI reference. The UI sends requests to the same-origin API, so no
separate frontend host or CORS setup is needed.

## 1. Create the workspace

```bash
gh auth status
gh auth refresh -h github.com -s codespace  # needed once; browser device flow
gh codespace create \
  -R shihab1zx/pairsense-grounding-api \
  -b main \
  -m basicLinux32gb \
  --idle-timeout 4h \
  --retention-period 24h \
  --default-permissions \
  -d pairsense-demo
gh codespace list
```

`basicLinux32gb` is **2 cores / 8 GB RAM / 32 GB storage**. The free quota is
measured in core-hours, so a two-core workspace uses two core-hours per
wall-clock hour.

## 2. Install the private environment

Create a local file (never commit it) containing one API key and the admin
token. The repository's `.gitignore` excludes `.env.*`.

```dotenv
PRIMARY_KIND=tfidf
PRIMARY_PATH=models/tfidf_directional.joblib
FALLBACK_KIND=heuristic
HEURISTIC_ENABLED=true
CACHE_ENABLED=false
RATE_LIMIT_PER_MIN=60000
API_KEYS=<one-long-random-key>
ADMIN_TOKEN=<one-long-random-token>
ENABLE_DOCS=true
ACCESS_LOG=false
METRICS_TOKEN=
PORT=8000
GIT_SHA=5db8d8f
```

For the current public demo, `API_KEYS` contains the operator's private key plus
the public demo key `pairsense-demo-2026`; keep only the public one in any
shared instructions.

```bash
NAME=$(gh codespace list --json name -q '.[] | select(.name|startswith("pairsense-demo")) | .name' | head -1)
gh codespace cp -c "$NAME" .env.demo remote:.pairsense.env
gh codespace ssh -c "$NAME" -- 'chmod 600 ~/.pairsense.env'
```

## 3. Build and start the API

```bash
gh codespace ssh -c "$NAME" -- 'cd /workspaces/pairsense-grounding-api &&
  docker build -t pairsense/api:demo . &&
  docker rm -f pairsense-cloud 2>/dev/null || true;
  docker run -d --name pairsense-cloud --restart unless-stopped \
    --network host --env-file /home/codespace/.pairsense.env \
    pairsense/api:demo'
gh codespace ssh -c "$NAME" -- 'sleep 8; curl -fsS http://127.0.0.1:8000/healthz'
```

`--network host` makes the listener visible to the port-forwarding agent; a
plain `-p 8000:8000` mapping was not detected by `gh codespace ports` in this
environment.

## 4. Publish a public HTTPS URL

### Option A — free Cloudflare Quick Tunnel (used for the load test)

```bash
gh codespace ssh -c "$NAME" -- 'cd ~ &&
  curl -fsSL -o cloudflared \
    https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 &&
  chmod +x cloudflared &&
  nohup ./cloudflared tunnel --url http://127.0.0.1:8000 --no-autoupdate \
    > ~/cloudflared.log 2>&1 &'
gh codespace ssh -c "$NAME" -- 'sleep 8; grep -o "https://[-a-z0-9]*\.trycloudflare\.com" ~/cloudflared.log | head -1'
```

The Quick Tunnel is free and account-free. Its URL is random and only lives
while the `cloudflared` process and Codespace are running.

### Option B — Codespaces forwarded port

```bash
# Keep this process alive while the URL is registered.
gh codespace ports forward 8000:8000 -c "$NAME"
# In a second terminal:
gh codespace ports visibility 8000:public -c "$NAME"
gh codespace ports -c "$NAME" --json sourcePort,browseUrl,visibility
```

The direct URL is
`https://<codespace-name>-8000.app.github.dev`. GitHub's public port proxy has
a per-port request-rate limit; use Cloudflare for sustained load testing.

## 5. Verify and demo

```bash
export API_KEY=<the API key from .env.demo>
export ADMIN_TOKEN=<the admin token from .env.demo>
export BASE_URL=https://<the public URL>

curl -fsS "$BASE_URL/healthz"
python scripts/demo.py --base-url "$BASE_URL" \
  --api-key "$API_KEY" --admin-token "$ADMIN_TOKEN"
```

The demo checks `/v1/nli`, `/v1/pairs`, `/v1/nli:batch`, disables and restores
the primary tier, and prints the tier counters.

## 6. Stop and delete

```bash
gh codespace stop -c "$NAME"
gh codespace delete -c "$NAME"
```

The stop releases compute; deletion removes the storage and any tunnel
processes. `--retention-period 24h` is a backstop if the workspace is left
stopped. Check `gh codespace list` until the workspace is gone. If you created a
Cloudflare tunnel only for the demo, stopping the Codespace is sufficient; no
Cloudflare resource remains.
