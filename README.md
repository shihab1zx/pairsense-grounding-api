# PairSense Grounding API

Directional claim verification for RAG and AI observability — a small, fast API
that decides whether one phrase supports another, enforces reversal consistency,
and degrades gracefully instead of failing.

This repository is the **bonus deployment package** for SemEval-2027 Task 2
(DiCo-NLI), Track 1. It contains a user-facing phrase-pair web app at `/`, the API reference at `/docs`, measured load and failure evidence, a cost model, system design, business plan and operator runbook.

**Latest research result:** `ens_nli_dir_llm` from the hierarchical-gate run, scored with `symmetric_neg`, achieved **0.8837 weighted F1**, **0.9314 SoftCons**, **0.9061 HardCons** and **0.7143 NEG F1** on 660 dev rows. It is the pre-registered primary and combines directional NLI predictions averaged over seeds 42/43/44 with Qwen2.5-1.5B LoRA predictions from seed 42. The lex-run `ens_plus_rl` scored 0.8777 in QUICK single-seed mode under `reversible_only`; this is a useful candidate but not a controlled comparison because decoding and run breadth differ. Neither research ensemble's final weights are available in the supplied archives. The live demo now runs the available four-label `lex_stage1` DeBERTa checkpoint; it is not either ensemble, and no official dev score is attributed to this checkpoint. The TF-IDF scores in [`docs/DESIGN.md`](docs/DESIGN.md) are a reproducible baseline, not the current live model's score. Details: [`evidence/research/latest_research_results.md`](evidence/research/latest_research_results.md), [`deploy/codespaces/LEX_MODEL.md`](deploy/codespaces/LEX_MODEL.md).

**Configuration profiles.**

- **Default configuration** (no environment variables): `PRIMARY_KIND=tfidf`,
  `PRIMARY_PATH=models/tfidf_directional.joblib`, `FALLBACK_KIND=heuristic`.
  Its model ladder is **TF-IDF -> heuristic** (two tiers).
- **Legacy GPU configuration** (optional): `PRIMARY_KIND=deberta`,
  `PRIMARY_PATH=models/deberta_cons_l1.0`, `FALLBACK_KIND=tfidf`,
  `MODEL_DEVICE=cuda`. Its model ladder is **DeBERTa -> TF-IDF -> heuristic**
  (three tiers). It is not the latest research ensemble.

> **Honest scope.** The bonus service was deployed on a free **2-core GitHub
> Codespace** and exercised through a public Cloudflare Quick Tunnel by an
> external GitHub Actions Locust runner. The cloud staircase and fallback drill
> are **measured**; the original 4-core laptop results are retained as separate
> local evidence. The latest Qwen + DeBERTa research ensemble is not present in
> this package; its service latency, throughput and cost are unknown. The legacy
> single-DeBERTa GPU profile is absent and its latency, throughput and bill are
> **modelled**, not measured. The live URL is temporary and free; it
> has no production SLA. `docs/DESIGN.md` §12 lists every claim as measured,
> modelled or design target.

## Try the demo UI

Open the service root (`/`) for the interactive PairSense interface: compare two phrases, inspect both inference directions and class probabilities, and view model tier and latency. Use `/docs` when you need the raw OpenAPI/Swagger reference. The UI calls the same-origin `/v1/pairs` endpoint, checks `/healthz`, and keeps any API key in the current page only.

## Deliverables

| File | What it is |
|---|---|
| [`docs/PairSense_Bonus_Package.pdf`](docs/PairSense_Bonus_Package.pdf) | Full submission: cover + design + business plan + costs + runbook (30 pages) |
| [`docs/DESIGN.pdf`](docs/DESIGN.pdf) | System design, architecture, resilience, load test, failure drill, cost model (16 pages) |
| [`docs/BUSINESS_PLAN.pdf`](docs/BUSINESS_PLAN.pdf) | Two-page startup business plan |
| [`docs/architecture.png`](docs/architecture.png) | Architecture diagram (SVG source alongside) |
| [`docs/COSTS.md`](docs/COSTS.md) | Generated cost model and unit economics |
| [`docs/RUNBOOK.md`](docs/RUNBOOK.md) | Deploy, verify, scale, failure drill, incident, teardown |
| `src/pairsense/static/index.html` | Responsive user-facing demo UI served at `/` |
| [`evidence/`](evidence/) | Raw Locust CSVs, summaries, Prometheus deltas, dashboards |
| [`research/dico_nli_task2_track1.ipynb`](research/dico_nli_task2_track1.ipynb) | Selected hierarchical-gate Track 1 notebook |
| [`evidence/research/latest_research_results.md`](evidence/research/latest_research_results.md) | Comparison, decoding caveats and serving status |
| [`evidence/research/dico_nli_results_20261219_011051.zip`](evidence/research/dico_nli_results_20261219_011051.zip) | Selected hierarchical-gate result archive; predictions and metadata, no model weights |

## Headline results (measured)

| Test | Result |
|---|---|
| Local 60 s no-cache staircase, 25 → 300 users | **Max sustained 200 users · 298.3 req/s · p95 420 ms · 0.00 % errors** |
| Local 90 s confirmation, 100 users | 207 req/s · p95 110 ms · p99 170 ms · 0 failures · 18,385 requests |
| Local hot-cache staircase | 331 req/s at 200 users · p95 310 ms · 0 % errors (~+11 % throughput) |
| **Cloud external staircase, 5 → 500 users** | **Max sustained 300 users · 406.7 req/s · p95 470 ms · 0.07 % errors** |
| **Cloud fallback drill, 25 → 300 users** | **106,971 pairs served by heuristic · 0 primary predictions · 0 errors · p95 320 ms at 300 users** |
| Local failure drill, primary model OFF | 21,173 pairs served by the heuristic tier · 0 primary predictions · 0 errors |

Harness: Locust 2.48, 60/20/15/5 mix of `/v1/nli`, `/v1/pairs`, `/v1/nli:batch`,
`/readyz`, on an i7-6700HQ (4 cores / 8 threads, 16 GB, no CUDA). The load
generator shares the same 4 cores as the service, so a dedicated cloud VM should
do better. At 250 users p95 is 560 ms (SLO missed); at 300 users p95 is 690 ms
with 0.62 % errors.

## Live cloud demo (measured, temporary)

| | |
|---|---|
| **Public HTTPS base URL** | **https://pairsense-ui-demo-4jvjjj6549pq3j5v4-8000.app.github.dev** (Codespaces, checked 2026-12-19; port 8000 public) |
| Source repository | https://github.com/shihab1zx/pairsense-grounding-api |
| Direct Codespaces URL | https://pairsense-ui-demo-4jvjjj6549pq3j5v4-8000.app.github.dev |
| Host | GitHub Codespaces `pairsense-ui-demo-4jvjjj6549pq3j5v4`, **2 vCPU / 8 GB RAM / 32 GB**; auto-stop after 1 hour idle, 24-hour retention |
| Runtime | Python 3.12-slim Docker image; lex-stage1 DeBERTa primary -> TF-IDF -> heuristic; CPU-only PyTorch; cache off |
| Inference authentication | No API key required for this demo; admin endpoints disabled |
| Interactive UI / API docs | [UI](https://pairsense-ui-demo-4jvjjj6549pq3j5v4-8000.app.github.dev/) · [Swagger docs](https://pairsense-ui-demo-4jvjjj6549pq3j5v4-8000.app.github.dev/docs) |
| Uptime scope | Codespaces forwarded port, no SLA; URL may change if the workspace is recreated |

The active Codespaces demo was checked on 2026-12-19: the web UI, `/healthz`, `/readyz`, `/docs` and `/v1/pairs` all returned HTTP 200. It runs the available lex-stage1 DeBERTa checkpoint, with TF-IDF and heuristic fallbacks; the final research ensemble weights are not in this service. Codespaces auto-stops after one idle hour and is deleted after 24 hours stopped. Historical capacity and fallback measurements used a different service image and do not describe this model deployment. Current checks: `evidence/cloud/current_endpoint_check.txt`.

```bash
# Set this after starting a new Quick Tunnel; see deploy/codespaces/README.md.
export BASE_URL="https://pairsense-ui-demo-4jvjjj6549pq3j5v4-8000.app.github.dev"
curl -s "$BASE_URL/v1/nli" \
  -H 'content-type: application/json' \
  -d '{"text1":"a man is playing a guitar",
       "text2":"a man is playing an instrument"}'
```

The historical cloud URL was temporary and used free infrastructure: GitHub
Codespaces consumes the personal core-hour quota and the Cloudflare Quick Tunnel
and public-repository Actions run cost $0. No card, subscription or paid upgrade
was used. The measured cloud capacity is **300 concurrent users, 406.7 req/s,
p95 470 ms, 0.07 % errors**; the raw CSVs and dashboard are in
`evidence/loadtest/cloud_capacity/` and the full stage table is in
`docs/DESIGN.md` §8.5. Rendered graphs: [cloud capacity](evidence/loadtest/cloud_capacity/cloud_capacity_dashboard.png)
and [cloud fallback drill](evidence/loadtest/cloud_failure/cloud_failure_dashboard.png).
Teardown is `gh codespace stop/delete`; see `docs/RUNBOOK.md` §6.

## Quickstart

Requires Python 3.11+ (the shipped TF-IDF artifact was serialized with
scikit-learn 1.9.1). The repo ships the artifact so the default configuration
runs on CPU without the (large) DeBERTa checkpoint.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

# terminal 1 — API on http://127.0.0.1:8000
.\run.ps1        # Windows PowerShell
# ./run.sh       # Linux / macOS
```

```bash
curl -s localhost:8000/v1/nli \
  -H 'content-type: application/json' \
  -d '{"text1":"a man is playing a guitar",
       "text2":"a man is playing an instrument"}'
```

```json
{
  "label": "EQUIVALENCE",
  "confidence": 0.6298,
  "probs": {"EQUIVALENCE": 0.6298, "FORWARD_ENTAILMENT": 0.1322,
            "BACKWARD_ENTAILMENT": 0.1438, "NEGATIVE_OTHER": 0.0941},
  "model": "tfidf-directional@tfidf_directional",
  "model_version": "track1-cons-l1.0-2026-12",
  "model_tier": "primary",
  "cached": false,
  "degraded": false,
  "latency_ms": 4.6,
  "request_id": "05f233f2a8664303989c4718a7351663"
}
```

The first call in a fresh process includes artifact load and is slower;
subsequent single-pair calls are single-digit milliseconds on CPU.

Both directions, with reversal algebra enforced:

```bash
curl -s localhost:8000/v1/pairs \
  -H 'content-type: application/json' \
  -d '{"text1":"a man is playing a guitar",
       "text2":"a man is playing an instrument"}' | jq '{consistent,decoding,forward:.forward.label,reverse:.reverse.label}'
```

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/nli` | One ordered pair → label + calibrated probabilities |
| `POST` | `/v1/nli:batch` | Up to 64 pairs in one call |
| `POST` | `/v1/pairs` | Both directions, `reversible_only` consistency decoding |
| `GET` | `/healthz`, `/readyz`, `/version` | Liveness, readiness, build/model metadata |
| `GET` | `/metrics` | Prometheus exposition |
| `POST` | `/admin/model` | Kill switch: enable/disable the primary tier (flushes cache) |
| `POST` | `/admin/cache/clear` | Flush the response cache |
| `GET` | `/admin/state` | Breaker, tier and cache state (admin token) |

Interactive docs are at `/docs` when `ENABLE_DOCS=true`.

### One-command live demo (including the kill switch)

With the service running:

```bash
python scripts/demo.py --base-url http://127.0.0.1:8000 --admin-token demo-admin
# cloud deployment with API keys:
python scripts/demo.py --base-url https://$DOMAIN \
  --api-key "$API_KEY" --admin-token "$ADMIN_TOKEN"
```

It calls `/v1/nli`, `/v1/pairs` and `/v1/nli:batch`, disables the primary tier,
shows a `degraded=true` response from the fallback, re-enables the primary and
prints the tier counters. The operator run against the live cloud demo is saved
in `evidence/cloud/live_demo.txt`; the public demo key can call the inference
endpoints, while the kill-switch token remains private. For the full load-test
failure drill see `docs/RUNBOOK.md` §4.

## Docker / cloud

```bash
cp .env.example .env          # set API_KEYS and ADMIN_TOKEN
docker compose up --build     # api + redis + prometheus + grafana
```

- **Single VM (fast path):** `deploy/vm/cloud-init.yaml` provisions Ubuntu 24.04,
  Docker and the Compose stack; `deploy/vm/bootstrap.sh` starts it behind Caddy
  with automatic TLS. It builds the CPU image by default and automatically
  builds `Dockerfile.gpu` when `PRIMARY_KIND=deberta`; it exits non-zero with
  logs if the API is not ready within 60 s. See `deploy/vm/README.md`.
- **Kubernetes (production path):** `deploy/k8s/` has namespace/config, a
  2–8 replica deployment with zone spread, HPA, ingress, NetworkPolicy,
  ServiceMonitor and an optional GPU patch.
- **Free Codespaces live demo (measured):** `deploy/codespaces/README.md` is the
  exact 2-core path used for the public HTTPS run. It uses the CPU Docker image,
  a free Cloudflare Quick Tunnel, and the repository's `Cloud load test`
  workflow for external Locust evidence. It is a temporary demo, not a
  production host.
- **Legacy single-DeBERTa GPU profile:** copy that checkpoint to `models/deberta_cons_l1.0/`, set
  `PRIMARY_KIND=deberta`, `FALLBACK_KIND=tfidf`, then re-run
  `deploy/vm/bootstrap.sh`. It builds `Dockerfile.gpu` automatically.
  `scripts/export_deberta.py` documents the expected export layout.

Guardrails: the AWS $20 actual / $10 forecast alerts and $50 hard cap are
**proposed settings, not verified as configured**. The measured demo used the
free Codespaces quota. Before any paid AWS deployment, create and verify the
budget alerts, tag resources `project=pairsense`, use spot for the GPU, and
follow the teardown checklist in `docs/RUNBOOK.md` §6.

## Resilience

Model ladder: the default configuration is TF-IDF -> heuristic; the GPU configuration is DeBERTa -> TF-IDF -> heuristic, with an
independent circuit breaker per tier, a bounded admission queue (`503` +
`Retry-After` instead of unbounded latency), and an admin kill switch. The
failure drill disables the primary, asserts every response is served by the
heuristic, and shows **zero** primary predictions and zero failed requests. The
cloud drill served 106,971 fallback pairs at 300 users, p95 320 ms and 0.00 %
errors. The admin toggle is process-local; the two-replica Compose demo either
scales to one replica for the drill or toggles each container (see
`docs/RUNBOOK.md` §4).

## Load test

```powershell
# service already running with CACHE_ENABLED=false
powershell -ExecutionPolicy Bypass -File loadtest/run_stages.ps1 `
  -Tag capacity_nocache -Users "25,50,100,150,200,250,300" -Duration 60
python loadtest/analyze_results.py --prefix capacity_nocache --p95-ms 500
```

Raw CSVs and the summary land in `evidence/loadtest/`. `analyze_results.py`
writes the dashboard PNG and `*_summary.csv/json`.

The deployed cloud run used the manual **Cloud load test** workflow (`.github/workflows/loadtest-cloud.yml`) from a GitHub-hosted runner, with the API key and admin token stored as repository secrets:

```bash
gh workflow run loadtest-cloud.yml \
  -R shihab1zx/pairsense-grounding-api \
  -f mode=capacity -f host="$BASE_URL" \
  -f users='5 10 20 30 50 75 100 150 200 250 300 350 400 450 500' \
  -f duration=45 -f tag=cloud
```

The workflow uploads the untouched Locust CSVs, summary, and dashboard as an
artifact. `mode=failure` disables the primary, asserts every response is from the
fallback, checks that the primary-tier metric did not move, and restores the
primary in an `always()` recovery step.

## Tests

```bash
pytest -q          # 26 passed
```

The suite covers label/reversal algebra, feature reproducibility, cache
behaviour (`CACHE_ENABLED=false` really means no cache), fallback order, breaker
state, API contracts and the admin kill switch.

### Revision notes: four merged improvements

1. **Generalized `symmetrize`.** The evaluation decoder accepts a single vector
   or a batch, validates matching shapes, requires a 1-D or 2-D array with
   exactly four labels on the last axis, and gives explicit errors.
2. **Accurate cache identity.** The cache key includes the primary kind, the
   artifact that actually loaded, whether the primary loaded, and the
   kill-switch state.
3. **Runnable default configuration.** The default configuration is TF-IDF
   primary + heuristic fallback, requiring no environment variables.
4. **Process-local kill-switch documentation.** `DESIGN.md` §5.3,
   `RUNBOOK.md` §3.2 and this README state that the toggle is per process and
   that the two-replica Compose drill must target each replica or use one.

The two regression tests added with these changes are single-vector/shape
validation for `symmetrize` and a warm-cache kill-switch test; they bring the
suite from 24 to 26 tests.

## Repository layout

```
src/pairsense/          FastAPI app, batching, cache, model ladder, metrics
.github/workflows/      CI: pytest on 3.11/3.12 + Docker smoke; manual cloud Locust
deploy/vm/              cloud-init, bootstrap, Caddy, production env template
deploy/k8s/             namespace, deployment, HPA, ingress, NetworkPolicy, GPU patch
deploy/codespaces/      free 2-core demo: Docker run, tunnel, verification, teardown
monitoring/             Prometheus rules, Grafana dashboard provisioning
loadtest/               Locust file, stage runner (PS1/sh), result analyzer
scripts/                cost model, architecture diagram, doc builder, demo, export
data/                   official Track 1 train/dev splits
models/                 shipped TF-IDF artifact (DeBERTa checkpoint not included)
tests/                  unit + API tests
docs/                   design, business plan, costs, runbook, PDFs
evidence/               raw load-test data, Prometheus deltas, dashboards
```

## Reproduce the documents

```bash
python scripts/make_architecture.py
python scripts/cost_model.py
python scripts/build_docs.py          # Markdown -> HTML -> PDF via headless Chrome
```

## Limitations

1. The live cloud demo is a free 2-core GitHub Codespace behind a free Cloudflare
   Quick Tunnel, not a production host. The tunnel has no SLA and its URL changes
   on restart; GitHub's direct port proxy is rate-limited. The measured cloud
   ceiling is 300 external users; 350 users already misses the p95 target.
2. The DeBERTa checkpoint is absent (`ZIP_INCLUDE_WEIGHTS=false`); the local and
   cloud primaries are the reproduced TF-IDF model. GPU numbers are estimates.
3. The local capacity run shared one laptop between Locust and the service; the
   cloud run used a separate GitHub Actions runner. Re-measure on the target
   production topology before quoting commercial capacity.
4. Compose uses a single Redis node; the Kubernetes path assumes managed,
   multi-AZ Redis for production.
5. No formal privacy review — add per-tenant retention and a DPA before handling
   customer text.

## License

MIT (code). The DiCo-NLI data and task follow the SemEval-2027 Task 2 terms.
