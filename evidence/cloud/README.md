# Live cloud evidence

These files were captured from the free GitHub Codespaces demo on 2026-12-13.
The service ran in Docker (`pairsense-cloud`, image `pairsense/api:cloud`) on a
2-vCPU / 8 GB West Europe workspace. The endpoint in the original captured
artifacts was the then-current Cloudflare Quick Tunnel; those raw records are
historical and have not been rewritten.

- Historical evidence URL: https://recent-entry-jenny-maintenance.trycloudflare.com
- Previously checked URL: https://statistics-technical-refinance-pcs.trycloudflare.com
  (HTTP 200 on 2026-12-13; temporary; no longer treated as current)
- Current active demo: https://pairsense-ui-demo-4jvjjj6549pq3j5v4-8000.app.github.dev (public port 8000, checked 2026-12-19); the root serves the UI.
- Direct fallback: https://pairsense-demo-7v5vvvw6qj6rfw6vr-8000.app.github.dev
- Public inference key: `pairsense-demo-2026` (demo-only; no admin rights)
- Image commit: `5db8d8f`

| File | What it is |
|---|---|
| `healthz.json`, `version.json` | Unauthenticated liveness and model/build metadata |
| `admin_state_after_capacity.json` | Tier, breaker and cache state after the external staircase |
| `metrics_after_capacity.txt` | Prometheus snapshot before the container was recreated for the final demo |
| `endpoint_checks.txt` | Public HTTPS checks for `/healthz`, `/readyz`, `/version`, `/openapi.json`, `/docs`, `/v1/nli`, `/v1/pairs`, `/v1/nli:batch`, plus missing/invalid-key responses |
| `live_demo.txt` | Operator `scripts/demo.py` run against the public URL, including the kill switch and recovery |
| `environment.txt` | Host/CPU/memory, Docker/container/image, repo commit, cloudflared location, and redacted config keys |
| `failure_verification.txt` | Cleaned counter/readiness excerpt from workflow run `49054281653` |
| `current_endpoint_check.txt` | Latest external DNS failure plus local health, readiness, docs and inference check |

Secrets are redacted. The admin token is not stored in this repository. These
are **measured** demo artifacts, not a production SLA or a cloud bill; see
`docs/DESIGN.md` §8.5 and §9.3 for the interpretation and limits. Quick Tunnel
hostnames change on restart; the current URL is not the URL used for the
archived load/failure runs. Those measurements remain valid for the captured
run, not as evidence that the newly issued hostname was re-load-tested.
