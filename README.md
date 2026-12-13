# PairSense Grounding API

Directional claim verification for RAG and AI observability — a small, fast API
that decides whether one phrase supports another, enforces reversal consistency,
and degrades gracefully instead of failing.

This repository is the **bonus deployment package** for SemEval-2027 Task 2
(DiCo-NLI), Track 1. It packages the team's `cons_l1.0` + `reversible_only`
system as a deployable service, with a measured load test, a failure drill, a
cost model, a design document and a two-page business plan.

**Model:** DeBERTa-v3-base `cons_l1.0`, `reversible_only` decoding · dev weighted
F1 **0.8219** (research checkpoint; not included in this package) · SoftCons **0.9191** · HardCons **0.8534** (official 660-row split). The default configuration uses the shipped TF-IDF artifact:
raw `/v1/nli` scores 0.6253 / 0.8809 / 0.6715, while `/v1/pairs` with
`reversible_only` scores **0.6294 / 0.9097 / 0.6859** on the same split.

**Configuration profiles.**

- **Default configuration** (no environment variables): `PRIMARY_KIND=tfidf`,
  `PRIMARY_PATH=models/tfidf_directional.joblib`, `FALLBACK_KIND=heuristic`.
  Its model ladder is **TF-IDF -> heuristic** (two tiers).
- **GPU configuration** (optional): `PRIMARY_KIND=deberta`,
  `PRIMARY_PATH=models/deberta_cons_l1.0`, `FALLBACK_KIND=tfidf`,
  `MODEL_DEVICE=cuda`. Its model ladder is **DeBERTa -> TF-IDF -> heuristic**
  (three tiers).

> **Honest scope.** No Docker installation or cloud credentials were available
> in the development environment, so the cloud steps are provided but were
> **not executed here**. The API, load tests and failure drill were run locally
> on a 4-core laptop—not against a cloud VM; the headline capacity number is
> therefore a conservative lower bound. GPU latency/throughput and cloud bills
> are **modelled**, not measured. `docs/DESIGN.md` §12 lists every claim as
> measured, modelled or design target. To complete the cloud/live-demo
> deliverable, run `deploy/vm/bootstrap.sh` on a VM with a public DNS name; see
> `deploy/vm/README.md`.

## Deliverables

| File | What it is |
|---|---|
| [`docs/PairSense_Bonus_Package.pdf`](docs/PairSense_Bonus_Package.pdf) | Full submission: cover + design + business plan + costs + runbook (22 pages) |
| [`docs/DESIGN.pdf`](docs/DESIGN.pdf) | System design, architecture, resilience, load test, failure drill, cost model (12 pages) |
| [`docs/BUSINESS_PLAN.pdf`](docs/BUSINESS_PLAN.pdf) | Two-page startup business plan |
| [`docs/architecture.png`](docs/architecture.png) | Architecture diagram (SVG source alongside) |
| [`docs/COSTS.md`](docs/COSTS.md) | Generated cost model and unit economics |
| [`docs/RUNBOOK.md`](docs/RUNBOOK.md) | Deploy, verify, scale, failure drill, incident, teardown |
| [`evidence/`](evidence/) | Raw Locust CSVs, summaries, Prometheus deltas, dashboards |

## Headline results (measured locally)

| Test | Result |
|---|---|
| 60 s no-cache staircase, 25 → 300 users | **Max sustained 200 users · 298.3 req/s · p95 420 ms · 0.00 % errors** |
| 90 s confirmation, 100 users | 207 req/s · p95 110 ms · p99 170 ms · 0 failures · 18,385 requests |
| Hot-cache staircase | 331 req/s at 200 users · p95 310 ms · 0 % errors (~+11 % throughput) |
| Failure drill, primary model OFF | 21,173 pairs served by the heuristic tier · 0 primary predictions · 0 errors |

Harness: Locust 2.48, 60/20/15/5 mix of `/v1/nli`, `/v1/pairs`, `/v1/nli:batch`,
`/readyz`, on an i7-6700HQ (4 cores / 8 threads, 16 GB, no CUDA). The load
generator shares the same 4 cores as the service, so a dedicated cloud VM should
do better. At 250 users p95 is 560 ms (SLO missed); at 300 users p95 is 690 ms
with 0.62 % errors.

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
prints the tier counters. For the full load-test failure drill see
`docs/RUNBOOK.md` §4.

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
- **Real DeBERTa:** copy the checkpoint to `models/deberta_cons_l1.0/`, set
  `PRIMARY_KIND=deberta`, `FALLBACK_KIND=tfidf`, then re-run
  `deploy/vm/bootstrap.sh`. It builds `Dockerfile.gpu` automatically.
  `scripts/export_deberta.py` documents the expected export layout.

Guardrails: create AWS Budgets ($20 actual / $10 forecast, $50 hard cap), tag
everything `project=pairsense`, use spot for the GPU, and follow the teardown
checklist in `docs/RUNBOOK.md` §6.

## Resilience

Model ladder: the default configuration is TF-IDF -> heuristic; the GPU configuration is DeBERTa -> TF-IDF -> heuristic, with an
independent circuit breaker per tier, a bounded admission queue (`503` +
`Retry-After` instead of unbounded latency), and an admin kill switch. The
failure drill disables the primary, asserts every response is served by the
heuristic, and shows **zero** primary predictions and zero failed requests while
staying inside the p95 SLO at 100 users. The admin toggle is process-local; the
two-replica Compose demo either scales to one replica for the drill or toggles
each container (see `docs/RUNBOOK.md` §4).

## Load test

```powershell
# service already running with CACHE_ENABLED=false
powershell -ExecutionPolicy Bypass -File loadtest/run_stages.ps1 `
  -Tag capacity_nocache -Users "25,50,100,150,200,250,300" -Duration 60
python loadtest/analyze_results.py --prefix capacity_nocache --p95-ms 500
```

Raw CSVs and the summary land in `evidence/loadtest/`. `analyze_results.py`
writes the dashboard PNG and `*_summary.csv/json`.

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
.github/workflows/      CI: pytest on 3.10/3.12 + Docker image smoke test
deploy/vm/              cloud-init, bootstrap, Caddy, production env template
deploy/k8s/             namespace, deployment, HPA, ingress, NetworkPolicy, GPU patch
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

1. The cloud deployment was reviewed but not executed here (no Docker or cloud credentials). The load-test evidence is from the local service, not the cloud VM.
2. The DeBERTa checkpoint is absent (`ZIP_INCLUDE_WEIGHTS=false`); the local
   primary is a faithfully reproduced TF-IDF model. GPU numbers are estimates.
3. Load generator and service share one laptop; re-run on separated hosts before
   quoting capacity commercially.
4. Compose uses a single Redis node; the Kubernetes path assumes managed,
   multi-AZ Redis for production.
5. No formal privacy review — add per-tenant retention and a DPA before handling
   customer text.

## License

MIT (code). The DiCo-NLI data and task follow the SemEval-2027 Task 2 terms.
