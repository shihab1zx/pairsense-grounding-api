# PairSense Grounding API — System Design

**SemEval-2027 Task 2 (DiCo-NLI) · Track 1 · Bonus deployment package**

| | |
|---|---|
| **Service** | `pairsense-api` 1.0.0 |
| **Web interface** | Responsive phrase-pair explorer at `/`; interactive API reference at `/docs` |
| **Latest research model** | `ens_nli_dir_llm`: directional NLI + Qwen2.5-1.5B LoRA · weighted F1 0.8837 on dev · `symmetric_neg` |
| **Latest model availability** | The research ensemble weights are absent; the demo uses the available four-label `lex_stage1` DeBERTa checkpoint, not the final ensemble |
| **Artifact (default)** | TF-IDF primary, heuristic fallback |
| **Legacy GPU profile** | DeBERTa-v3-base primary, TF-IDF fallback, lexical last resort; separate from the latest research ensemble |
| **Deployment** | GitHub Codespaces live demo (2 vCPU / 8 GB; 1-hour idle stop, 24-hour retention); AWS single-VM or multi-AZ Kubernetes production design |
| **Live demo** | [https://pairsense-ui-demo-4jvjjj6549pq3j5v4-8000.app.github.dev](https://pairsense-ui-demo-4jvjjj6549pq3j5v4-8000.app.github.dev) (public port 8000; UI at `/`, API docs at `/docs`; checked 2026-12-19) |
| **SLO** | p95 ≤ 500 ms, error rate < 1 %, 99.9 % monthly availability target |
| **Evidence** | Raw Locust CSVs, dashboards, failure drill, cost model (this repository) |

---

## 1. Executive summary

PairSense is a directional claim-verification API for RAG and AI-observability
pipelines. A caller sends two short phrases and receives one of four labels —
`EQUIVALENCE`, `FORWARD_ENTAILMENT`, `BACKWARD_ENTAILMENT`, `NEGATIVE_OTHER` —
with calibrated probabilities. The `/v1/pairs` endpoint additionally enforces
the reversal algebra (swapping the phrases must swap forward/backward), which
generic LLM judges do not guarantee.

The system is designed as a stateless FastAPI service with micro-batching, a
two-level cache, and per-tier circuit breakers. The **default configuration**
runs a two-tier ladder, **TF-IDF -> heuristic**; the optional **GPU
configuration** runs **DeBERTa -> TF-IDF -> heuristic**. If the GPU model is
unavailable, the service degrades to TF-IDF and then to the lexical heuristic;
**every request still receives a label**. The
failure drill in §9 proves this with the primary model switched off: locally,
21,173 pairs served, 0 errors, 0 primary-tier predictions; on the live cloud
host, 106,971 fallback pairs at 300 users, 0 errors and 0 primary predictions.

On a 4-core laptop the no-cache service sustained **200 concurrent Locust users
at 298 req/s, p95 420 ms, 0.00 % errors**. A hot cache raises the sustained load
to **331 req/s at 200 users, p95 310 ms**. A free 2-core GitHub Codespace live
demo was also deployed and exercised by an external GitHub Actions Locust
runner; its measured staircase is in §8.5. Cloud GPU throughput and cost remain
clearly labelled as *modelled* numbers, not measured ones.

---

## 2. Product and task

### 2.1 The modelling problem

Track 1 of DiCo-NLI is a four-way, **ordered** phrase-pair classification task.
The order carries meaning: "a man is playing a guitar" → "a man is playing an
instrument" is a forward entailment, while the reverse pair is a backward
entailment. `NEGATIVE_OTHER` has no official reverse.

The pre-registered primary in the supplied full research snapshot is
`ens_nli_dir_llm`. Its official metrics use `symmetric_neg` decoding on all
660 development rows. Its directional NLI member averages seeds 42, 43 and 44;
the Qwen2.5-1.5B LoRA member uses seed 42. The score is one ensemble, not
three independent ensemble scores. The lex-run archive has
`QUICK=true`: its best result `ens_plus_rl` is a one-seed result using
`reversible_only`. Since decoding and run breadth differ, this is not a
controlled head-to-head comparison. The hierarchical archive contains no
model weights, so research results are not deployed; all API capacity and
failure measurements still apply only to the packaged TF-IDF -> heuristic
ladder.

| Research candidate | Decoder | Weighted F1 | SoftCons | HardCons | NEG F1 | Evidence scope |
|---|---|---:|---:|---:|---:|---|
| **`ens_nli_dir_llm` (pre-registered primary)** | `symmetric_neg` | **0.8837** | **0.9314** | **0.9061** | **0.7143** | Full run; NLI seeds 42–44, Qwen seed 42 |
| `ens_plus_rl` (lex run) | `reversible_only` | 0.8777 | 0.9314 | 0.9061 | 0.6977 | QUICK; seed 42 only |
| `ens_nli_llm` (lex run) | `reversible_only` | 0.8730 | 0.9097 | 0.8881 | 0.6810 | QUICK; seed 42 only |
| `ens_hier_joint` | `symmetric_neg` | 0.8724 | 0.9206 | 0.8953 | 0.6842 | Cross-experiment ensemble |
| `ens_hier_gate` | `symmetric_neg` | 0.8697 | 0.9170 | 0.8917 | 0.6783 | Cross-experiment ensemble |

`symmetric_neg` assumes `NEGATIVE_OTHER` is self-reversing for decoding; it is
an experimental assumption, not an organizer-defined reverse mapping. Keep
this distinction explicit and do not treat consistency scores across decoders
as directly comparable. Full snapshot and archive links are in
`evidence/research/latest_research_results.md`.

| Actually packaged / served model | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|
| TF-IDF directional, raw `/v1/nli` (reproduced) | 0.6253 | 0.8809 | 0.6715 |
| **TF-IDF directional, `/v1/pairs` `reversible_only` (reproduced)** | **0.6294** | **0.9097** | **0.6859** |
| TF-IDF directional, `symmetric_neg` (reproduced) | 0.6427 | 0.9350 | 0.7004 |
| Lexical heuristic, any decoding (reproduced) | 0.3901 | 0.3249 | 0.2924 |

The TF-IDF reproduction is byte-identical to the team's saved `none` and
`symmetric_neg` prediction files (660/660 rows). `reversible_only` is the
production decoding used by `/v1/pairs`; on this artifact it improves the raw
`/v1/nli` weighted F1 from 0.6253 to 0.6294 and SoftCons from 0.8809 to 0.9097.
All three modes are reported in `evidence/fallback_report.json`.

### 2.2 Why an API, not a notebook

Three product needs follow directly from the task:

1. **Directional answers.** Most NLI services collapse direction; PairSense
   returns it explicitly and can enforce consistency across the two orders.
2. **Calibrated uncertainty.** A RAG guardrail needs probabilities, not just a
   label, so it can abstain or escalate.
3. **Cheap, predictable serving.** Claim verification runs on every generated
   sentence; token-based LLM judging is 100–1000× more expensive per check.

---

## 3. Requirements and SLOs

| Requirement | Target | How it is met |
|---|---|---|
| Latency | p95 ≤ 500 ms per request | micro-batching, warm models, cache, CPU tiers |
| Errors | < 1 % of requests | bounded queue → fast 503, circuit breakers, fallback ladder |
| Availability | 99.9 % monthly (design target) | stateless pods, multi-AZ, health probes, HPA |
| Correctness | official Track 1 metrics | exact feature pipeline + `reversible_only` decoding |
| Resilience | survive primary-model loss | configured fallback ladder, admin kill switch |
| Observability | latency, errors, tier mix, breaker state | Prometheus + Grafana + alert rules |
| Cost | < $0.02 per 1k requests at launch | $619/month at 20 req/s planning load (§10) |

The SLO is deliberately defined on the **service**, not on a single replica:
the Kubernetes deployment runs at least two pods across zones and a
PodDisruptionBudget of two.

### 3.1 Assignment design-requirement map

| Assignment requirement | Where it is handled |
|---|---|
| Load balancing and autoscaling | Caddy/ALB + ingress-nginx in §4/§6; HPA at 60 % CPU, 2–8 replicas, and zone/hostname spread in §6.2 |
| Model serving suited to model size and latency | FastAPI + uvicorn, warm tiers, 8 ms micro-batching and 1.5 s primary timeout in §4.1–§4.2 |
| Queue for slow requests, and caching | Bounded admission queue with fast `503` + `Retry-After` (§4.2), Redis with in-process LRU fallback (§4.1) |
| Database or storage | S3 for versioned artifacts/eval snapshots, ECR for images, Redis for cache; customer text is not stored by default (§4.1) |
| Multi-zone fault tolerance, health checks and retries | Zone/hostname topology spread, liveness/readiness probes, PDB, multi-AZ data services, retry guidance and `Retry-After` (§5–§6) |
| Fallback when the model is down or slow | Two-tier CPU / three-tier GPU ladder, per-tier circuit breakers, kill switch (§5) |
| Monitoring, alerts and security | Prometheus/Grafana, SLO alerts, API keys, admin/metrics protection, ingress and NetworkPolicy limits (§7, §11) |
| Cost estimate at low and peak traffic | Three-stage model: demo, launch and growth, with measured-throughput unit economics (§10, `COSTS.md`) |

---

## 4. Architecture

![PairSense deployment architecture](architecture.png)

### 4.1 Components

| Layer | Component | Responsibility |
|---|---|---|
| Edge | Caddy (VM) / AWS ALB + ingress-nginx (K8s) | TLS, HTTP/2, request limits, health routing |
| API | `pairsense-api` (FastAPI + uvicorn) | auth, rate limit, validation, decoding, metrics |
| Batching | in-process ASGI micro-batcher | coalesce ≤ 32 pairs within an 8 ms window |
| Cache | Redis 7 + in-process LRU | key = `sha256(model_version / model_identity / text1 / text2)`, TTL 1 h |
| Storage | S3 (model artifacts, eval snapshots) + ECR | versioned, immutable inputs; no customer text stored by default |
| Primary | configured primary tier | TF-IDF (default) or legacy single DeBERTa-v3-base `cons_l1.0` (GPU), warm, 1.5 s timeout; neither is the latest Qwen + DeBERTa research ensemble |
| Fallback | configured fallback tier | heuristic (default) or TF-IDF (GPU), CPU, no GPU dependency |
| Last resort | lexical containment rules | appended when not already the fallback; cannot fail |
| Observability | Prometheus, Grafana, Alertmanager | SLO dashboards, pager alerts, tier attribution |
| Control | `/admin/model`, `/admin/cache/clear` | kill switch, cache purge, failure drills |

`model_identity` combines `PRIMARY_KIND`, the artifact that actually loaded,
whether the primary loaded successfully, and the kill-switch state. A config
change, model swap or kill-switch toggle therefore cannot reuse probabilities
generated by a different artifact or tier.

### 4.2 Request lifecycle

1. **Edge** terminates TLS and forwards to a healthy pod.
2. **Middleware** assigns `X-Request-ID`, enforces a 2 MB body cap, and records
   the request in Prometheus.
3. **Auth / rate limit** compares API keys in constant time and applies a
   per-key sliding-window limit (default 12,000 req/min; `0` disables it).
4. **Validation** enforces 1–512 characters per phrase and ≤ 64 pairs per batch.
5. **Cache lookup** returns raw directional probabilities. Pair-level decoding
   is applied *after* the cache, so cached and fresh responses are identical.
6. **Micro-batcher** queues the pair, waits at most 8 ms for neighbours, and runs
   one model call for the whole batch. The queue is bounded at 256; overflow
   returns `503` with `Retry-After` instead of growing latency without limit.
7. **Model ladder** attempts the primary, then the fallback, then the heuristic.
   Each tier has its own circuit breaker.
8. **Response** includes label, confidence, full probability vector, model and
   tier identifiers, `degraded`, `cached`, `latency_ms`, and `request_id`.

### 4.3 Reversal-aware decoding

For `/v1/pairs` the service scores both orders and applies the team's
`reversible_only` rule:

```
p_rev = p[q_rev]                       # swap FORWARD <-> BACKWARD
out[EQ, FWD, BWD] = ½ (p + p_rev)      # only the reversible labels
out[NEG]          = p[NEG]             # NEGATIVE_OTHER has no official reverse
out              /= out.sum()
```

The reverse response is the permutation of the forward distribution, so the
pair is guaranteed to be consistent unless the forward label is
`NEGATIVE_OTHER`. The API reports `consistent` explicitly.

---

## 5. Resilience model

### 5.1 Failure modes and responses

| Failure | Detection | Response | User impact |
|---|---|---|---|
| GPU OOM / bad weights | exception in tier call | breaker opens, TF-IDF serves | quality drop only |
| GPU hang | 1.5 s future timeout | breaker opens, TF-IDF serves | +latency once |
| TF-IDF artifact missing | load error at boot | heuristic serves | quality drop only |
| Redis down | get/set exception | in-process LRU takes over | none |
| Queue saturation | `QueueFull` | `503` + `Retry-After` | fast rejection |
| Pod crash | readiness probe | K8s reschedules / HPA replaces | brief, other pods serve |
| AZ loss | zone-scoped traffic | remaining zones absorb load | none if capacity allows |

### 5.2 Circuit breaker

Each tier has an independent breaker: **3 consecutive failures open the circuit
for 30 s**, after which one half-open probe is allowed. A success closes the
breaker and resets the counter. Breaker state is exported as
`pairsense_circuit_open{tier=...}` and alerted on. The primary call runs in a
single-thread executor so a hung GPU call cannot block the event loop; the
timeout is enforced by the ladder, not by the model.

Inference is a pure function of the pair, so the edge, SDK and internal callers
can safely retry: retries use bounded exponential backoff with jitter, and a
`503` carries `Retry-After` so clients back off instead of adding load. Health
checks remove a bad pod from the load-balancer pool before retries reach it.

### 5.3 Kill switch

`POST /admin/model {"primary_enabled": false}` is protected by
`X-Admin-Token`. It flips the ladder *and flushes the cache*, because cached
probabilities carry the tier that produced them; without the flush a disabled
model could still be served from a stale hit. `POST /admin/cache/clear` is
available separately for cache drills.

The toggle is process-local. The two-replica Compose demo therefore needs the
toggle sent to each container (or the drill run with one replica); the measured
drill in §9 uses a single process. A production deployment should back the
switch with a shared feature flag so every replica observes it.

### 5.4 Research quality and deployed fallback quality (measured)

| Model / tier | Weighted F1 | SoftCons | HardCons | Runtime status |
|---|---:|---:|---:|---|
| `ens_nli_dir_llm` selected research result (`symmetric_neg`) | 0.8837 | 0.9314 | 0.9061 | Weights not packaged or deployed; inference cost unmeasured |
| TF-IDF, `/v1/pairs` (reproduced) | 0.6294 | 0.9097 | 0.6859 | Packaged CPU primary |
| Lexical heuristic (reproduced) | 0.3901 | 0.3249 | 0.2924 | Packaged fallback |

The packaged default configuration starts at the TF-IDF row and falls back to
the heuristic row. The live Codespaces demo instead loads the available
four-label `lex_stage1` DeBERTa checkpoint, then TF-IDF and the heuristic. It is
not the final research ensemble and has not been scored on the official dev
split. The separate legacy GPU profile starts at DeBERTa and uses all three
packaged tiers; it is not the selected hierarchical research model. The TF-IDF row is the
default configuration's `/v1/pairs` baseline; raw `/v1/nli` is
0.6253 / 0.8809 / 0.6715. The ladder is intentionally graceful: availability is preserved at every rung,
and the loss is a quality degradation the caller can see via `degraded` and
`model_tier`. The `/readyz` endpoint returns `200` with `X-Model-Degraded: 1`
rather than failing, so a load balancer keeps the pod in service.

---

## 6. Deployment topology

### 6.1 Single VM (demo path)

`deploy/vm/cloud-init.yaml` provisions Ubuntu 24.04, installs Docker, configures
the firewall, and creates `/opt/pairsense`. After the repository is copied
there, `deploy/vm/bootstrap.sh` copies `.env.prod` to `.env`, builds the CPU
image by default (or `Dockerfile.gpu` when `PRIMARY_KIND=deberta`), starts
Caddy, Prometheus and Grafana, and exits non-zero with container logs if
readiness is not reached within 60 s. Recommended sizes:

- **GPU demo:** `g5.xlarge` (1× A10G, 4 vCPU, 16 GiB), spot.
- **CPU-only demo:** `c7g.xlarge` (4 vCPU, 8 GiB), on-demand.

Only 22/80/443 are opened. TLS certificates come from Let's Encrypt through
Caddy; a `sslip.io` hostname works when no domain is available.

### 6.2 Kubernetes (production path)

`deploy/k8s/` contains namespace/config, deployment, HPA, ingress,
NetworkPolicy and ServiceMonitor manifests. The deployment:

- runs 2–8 replicas with `topologySpreadConstraints` on zone and hostname;
- sets a PodDisruptionBudget of 2;
- runs the CPU default (TF-IDF -> heuristic); applying `gpu-patch.yaml` moves it
  to a GPU node pool and switches to DeBERTa -> TF-IDF;
- exposes `/metrics` only to the monitoring namespace via NetworkPolicy and
  blocks it at the ingress;
- mounts the TF-IDF artifact as an image layer, so a missing GPU never blocks
  startup.

### 6.3 Release and rollback

Artifacts are stored in S3 with a SHA-256 manifest; the image tag embeds the git
SHA. CI runs `pytest`, builds the image, pushes to ECR, and applies a canary
(10 % of traffic) before a rolling update. Rollback is one `kubectl rollout undo`
or a re-point of the Compose image tag. Model version and model identity are
part of the cache key, so a rollback cannot serve probabilities from the wrong
model.

---

## 7. Observability

The service exports:

| Metric | Type | Why |
|---|---|---|
| `pairsense_requests_total{endpoint,method,status}` | counter | traffic and error budget |
| `pairsense_request_duration_seconds{endpoint}` | histogram | p50/p95/p99 SLO |
| `pairsense_inference_duration_seconds{tier}` | histogram | model latency vs HTTP latency |
| `pairsense_batch_size` | histogram | batching efficiency |
| `pairsense_cache_events_total{event}` | counter | hit rate and Redis health |
| `pairsense_model_tier_total{tier}` | counter | served-by-tier mix (`tfidf`, `heuristic`, or `deberta`) |
| `pairsense_fallback_total{from_tier,to_tier}` | counter | degradation events |
| `pairsense_model_errors_total{tier}` | counter | model health |
| `pairsense_circuit_open{tier}` | gauge | breaker state |
| `pairsense_queue_depth`, `pairsense_inflight` | gauge | saturation |
| `pairsense_primary_enabled` | gauge | kill-switch state |
| `pairsense_primary_loaded` | gauge | primary artifact loaded (0 = degraded) |

Grafana ships with a provisioned dashboard (`monitoring/grafana/dashboards/
pairsense.json`). Alert rules cover: p95 > 500 ms for 5 min, error rate > 1 %
for 5 min, any breaker open for 2 min, queue depth > 128 for 2 min, and
fallback ratio > 10 % for 10 min. A separate page alert fires when the
configured primary artifact did not load (`pairsense_primary_loaded == 0`).

---

## 8. Load test — method and results

### 8.1 Method

- **Tool:** Locust 2.48.0, headless, one process per stage.
- **Traffic mix:** 60 % `/v1/nli`, 20 % `/v1/pairs`, 15 % `/v1/nli:batch` (8
  pairs), 5 % `/readyz` — an observability customer's realistic mix.
- **Data:** the official 660-row dev split, sampled uniformly.
- **Configuration:** cache **off** (`NullCache`), rate limit effectively off,
  access log off, single uvicorn worker, default configuration (TF-IDF primary
+ heuristic fallback).
- **Stages:** 25, 50, 100, 150, 200, 250, 300 users; 60 s each; spawn rate
  `users/10` per second.
- **Harness:** i7-6700HQ (4 cores / 8 threads), 16 GB, no CUDA; **the load
  generator shares the same 4 cores as the service**, so results are a
  conservative lower bound for a dedicated cloud VM.

Raw Locust CSVs, `capacity_nocache_summary.csv/json` and the dashboard are in
`evidence/loadtest/`.

### 8.2 Results

| Concurrent users | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Errors |
|---:|---:|---:|---:|---:|---:|
| 25 | 54.8 | 23 | 43 | 57 | 0.00 % |
| 50 | 106.4 | 26 | 56 | 85 | 0.00 % |
| 100 | 198.1 | 53 | 140 | 240 | 0.00 % |
| 150 | 261.8 | 110 | 280 | 460 | 0.00 % |
| **200** | **298.3** | **200** | **420** | **540** | **0.00 %** |
| 250 | 320.0 | 320 | 560 | 650 | 0.00 % |
| 300 | 325.2 | 460 | 690 | 860 | 0.62 % |

![Load test dashboard](../evidence/loadtest/capacity_nocache_dashboard.png)

**Maximum sustained load at the stated SLO: 200 concurrent users, 298 req/s,
p95 420 ms, 0.00 % errors.** The bottleneck is CPU: throughput plateaus at
~325 req/s and p95 crosses 500 ms between 200 and 250 users. At 300 users the
error budget is technically still met (0.62 %) but the latency SLO is not, so
300 is not a valid operating point.

A separate 90 s run at 100 users confirmed stability: **207 req/s, p95 110 ms,
p99 170 ms, 0 failures over 18,385 requests**, with 40,185 model pairs served
(446 pairs/s). The longer run shows that the 60 s staircase is slightly
pessimistic because it includes ramp-up and JIT/cache warm-up.

### 8.3 Cache benefit

With the same traffic mix and a **hot working set** (the same claims recur, as
they do in an observability pipeline), the service sustained **331 req/s at 200
users, p95 310 ms, 0.00 % errors** - about **+11 % throughput** over the
no-cache run, and p95 falls from 420 ms to 310 ms (-26 %). Raw data is in
`evidence/loadtest/hotcache/`.

### 8.4 Reading the curve honestly

- The SLO is **latency-bound**, not error-bound. The service does not return
  errors until the queue saturates; it slows down first. That is the intended
  behaviour for a verification API: a slow answer is more useful than a wrong
  one, and the bounded queue protects the process.
- Co-locating Locust with the service inflates tail latency. A dedicated 4-vCPU
  VM should meet 200 users with more headroom; this is stated as an expectation,
  not a measurement.
- The 30 s pilot staircase (`evidence/loadtest/short30s/`) gave noisier,
  non-monotonic tails. Only the 60 s data is used for the capacity claim.

### 8.5 Live cloud staircase (measured, external client)

The bonus demo was also measured on the free cloud host used for the live URL:
a **2-vCPU / 8 GB GitHub Codespace in West Europe**, running the Python 3.12
Docker image with the default TF-IDF -> heuristic ladder, cache off, no Redis,
and a 60,000 req/min application limit. Locust 2.48 ran on a separate
GitHub-hosted Ubuntu runner and sent the same 60/20/15/5 mix through the public
Cloudflare Quick Tunnel. Each stage ran for 45 s; the load generator did not
share CPU with the service.

| Users | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Errors |
|---:|---:|---:|---:|---:|---:|
| 5 | 8.0 | 190 | 220 | 400 | 0.00 % |
| 10 | 15.1 | 190 | 220 | 280 | 0.00 % |
| 20 | 30.2 | 180 | 210 | 290 | 0.00 % |
| 30 | 46.1 | 180 | 210 | 300 | 0.00 % |
| 50 | 76.5 | 180 | 210 | 290 | 0.00 % |
| 75 | 115.9 | 180 | 210 | 280 | 0.00 % |
| 100 | 153.3 | 180 | 210 | 310 | 0.00 % |
| 150 | 250.1 | 140 | 180 | 250 | 0.00 % |
| 200 | 324.1 | 140 | 250 | 350 | 0.00 % |
| 250 | 387.8 | 150 | 340 | 450 | 0.00 % |
| **300** | **406.7** | **240** | **470** | **650** | **0.07 %** |
| 350 | 430.9 | 310 | 560 | 720 | 0.38 % |
| 400 | 441.5 | 400 | 720 | 940 | 2.98 % |
| 450 | 472.1 | 470 | 710 | 860 | 8.56 % |
| 500 | 506.9 | 540 | 740 | 830 | 17.50 % |

**Maximum sustained cloud load at the stated SLO: 300 concurrent users,
406.7 req/s, p95 470 ms, 0.07 % errors** (18,262 requests in the stage). The 350
user stage misses the latency SLO at 560 ms; 400+ users also exceed the 1 %
error budget because the inference queue returns `503 inference queue full` and
the edge returns some `429`s. The 13 errors in the 300-user stage are all
one-instant HTTP 429s from the forwarding edge; the application's
`pairsense_rejected_total` counter stayed empty, so they are not application
rate limiting.

This is a **temporary Codespaces demo, not a production capacity claim**: the edge is a Quick
Tunnel with no SLA, and the 2-core workspace is shared with the workspace agent.
The raw CSVs, combined summary and rendered dashboard are in
`evidence/loadtest/cloud_capacity/`; the complete workflow is
`.github/workflows/loadtest-cloud.yml`.

![Cloud capacity dashboard](../evidence/loadtest/cloud_capacity/cloud_capacity_dashboard.png)

---

## 9. Failure drill — primary model switched off

### 9.1 Procedure

1. Start the service with cache disabled and the default configuration
   (TF-IDF primary, heuristic fallback) loaded.
2. `POST /admin/model {"primary_enabled": false}` with `X-Admin-Token`.
3. Verify `/v1/nli` returns `model_tier="heuristic"`, `degraded=true`.
4. Run Locust at 25/50/100 users for 30 s each with `EXPECT_FALLBACK=1`; the
   Locust check fails any response served by the primary tier.
5. Re-enable the primary and confirm recovery.

### 9.2 Results

| Users | Throughput | p95 | Errors | Tier served |
|---:|---:|---:|---:|---|
| 25 | 50.4 req/s | 36 ms | 0.00 % | heuristic |
| 50 | 99.4 req/s | 36 ms | 0.00 % | heuristic |
| 100 | 182.0 req/s | 210 ms | 0.00 % | heuristic |

Server-side Prometheus deltas over the drill:

```
pairsense_model_tier_total{tier="tfidf"}      0
pairsense_model_tier_total{tier="heuristic"}  21173
pairsense_fallback_total{from="tfidf",to="heuristic"} 21173
pairsense_circuit_open{tier="tfidf"}          0
```

**21,173 pairs served, 0 by the primary, 0 errors, 0 failed requests.** The
service stayed inside the 500 ms p95 SLO at 100 users while running on the
weakest tier. Recovery after `primary_enabled=true` was immediate and the cache
was flushed as part of the toggle.

![Failure drill dashboard](../evidence/loadtest/failure_dashboard.png)

### 9.3 Cloud failure drill (measured, external client)

The same drill was repeated on the live 2-core Codespace through the Cloudflare
tunnel. The workflow disabled the primary, checked a real degraded response,
ran Locust at **25/50/100/200/300 users** for 45 s each with
`EXPECT_FALLBACK=1`, then verified the Prometheus counters and restored the
primary in an `always()` recovery step.

| Users | Throughput | p95 | p99 | Errors | Tier served |
|---:|---:|---:|---:|---:|---|
| 25 | 41.3 req/s | 170 ms | 260 ms | 0.00 % | heuristic |
| 50 | 82.6 req/s | 170 ms | 230 ms | 0.00 % | heuristic |
| 100 | 163.7 req/s | 170 ms | 240 ms | 0.00 % | heuristic |
| 200 | 326.3 req/s | 200 ms | 280 ms | 0.00 % | heuristic |
| **300** | **467.5 req/s** | **320 ms** | **410 ms** | **0.00 %** | **heuristic** |

The workflow log records the counter delta:

```
pairsense_model_tier_total{tier="tfidf"}      unchanged (delta 0)
pairsense_model_tier_total{tier="heuristic"}  +106,971 pairs
x-model-degraded: 1
{"status":"degraded","primary_loaded":true,"primary_enabled":false,
 "tiers":["tfidf","heuristic"],"cache":"none"}
```

**106,971 pairs served by the fallback, zero primary predictions, zero failed
requests, and the 500 ms p95 SLO met through 300 users.** The primary was
restored successfully after the run. Raw CSVs, the dashboard and the verification
log are in `evidence/loadtest/cloud_failure/` and
`evidence/cloud/failure_verification.txt`.

![Cloud failure drill dashboard](../evidence/loadtest/cloud_failure/cloud_failure_dashboard.png)

---

## 10. Cost model

A reproducible model lives in `scripts/cost_model.py`; the generated table is
`docs/COSTS.md` and the machine-readable version is `docs/cost_model.json`.
Prices are AWS `us-east-1` on-demand list prices (December 2026) and are
estimates, not a bill.

| Stage | What it is | Monthly | Unit cost (planning load) |
|---|---|---:|---:|
| A. Demo day | one `g5.xlarge` spot VM for 4 h | **$2.09** | n/a |
| B. Launch | 1 GPU spot + 2 CPU pods + ALB + Redis + NAT | **$619** | $0.0118 / 1k @ 20 req/s |
| C. Growth | 2 GPU + 3 CPU pods, 3 AZ, HA Redis | **$1,228** | $0.0078 / 1k @ 60 req/s |

The demo is cheap enough to run on free credits. The bonus live demo actually
used a free 2-core GitHub Codespaces workspace and a Cloudflare Quick Tunnel and
cost **$0.00 within the personal quota**; it is a validation path, separate from
the AWS Stage A/B/C model. The launch stage breaks even at roughly 13 customers
on the $49 Starter plan; the growth stage at roughly 4 customers on the $299
Growth plan (or ~9 at a $150 blended ARPU; see the business plan). Guardrails:
proposed AWS Budgets at $20 actual / $10 forecast, a $50 cap, spot for GPUs,
15-day Prometheus retention, and a teardown checklist. The budget thresholds
are recommendations in this design, not evidence that an AWS Budget was
created; the measured demo used free GitHub Codespaces quota.

The AWS GPU unit-cost figures assume the legacy single-DeBERTa profile. They do
not include the selected hierarchical NLI + Qwen2.5-1.5B LoRA research ensemble.
Its weights are unavailable in the supplied archive, so its service throughput
and cost per 1,000 requests have not been measured or priced.

---

## 11. Security and operations

- **Secrets:** `.env.prod` only (never committed); `openssl rand -hex 32` for
  admin, metrics, Redis and Grafana secrets; Docker secrets or SSM in K8s.
- **Auth:** constant-time API-key comparison; per-key rate limiting; the admin
  endpoint has a separate token. `/metrics` is not exposed by Caddy or the
  ingress; Prometheus scrapes it over the private network. If `METRICS_TOKEN`
  is set, add the matching `X-Metrics-Token` header to the scraper.
- **Input limits:** 512 characters per phrase, 64 pairs per batch, 2 MB body.
- **Network:** only 80/443 public; Prometheus and Redis on private networks;
  NetworkPolicy restricts `/metrics` to the monitoring namespace in Kubernetes.
- **Containers:** non-root user, read-only model layer, no shell in the runtime
  image, pinned base images.
- **Data:** requests are not logged by default (`ACCESS_LOG=false`); only
  metadata and metrics are retained.

The full operator procedure is in `docs/RUNBOOK.md`: deploy, verify, rollback,
failure drill, scale, incident checklist, teardown.

---

## 12. What was actually exercised vs modelled

| Claim | Status |
|---|---|
| API endpoints, batching, cache, ladder, kill switch | **measured** locally (pytest + curl) |
| TF-IDF / heuristic dev quality | **measured** on the official split |
| Latest hierarchical research primary `ens_nli_dir_llm`: 0.8837 weighted F1, 0.9314 SoftCons, 0.9061 HardCons (`symmetric_neg`; NLI seeds 42/43/44, Qwen seed 42; weights not packaged) | **measured on dev only**; weights absent from the archive and not in the service |
| 200 users, 298 req/s, p95 420 ms, 0 % errors | **measured** on a 4-core laptop shared with Locust |
| 331 req/s with a hot cache | **measured**, same caveat |
| 21,173 fallback pairs, 0 primary | **measured** during the local failure drill |
| 300 users, 406.7 req/s, p95 470 ms, 0.07 % errors | **measured** on the free 2-core Codespace from a separate Actions runner |
| 300-user cloud fallback drill | **measured** on the same live host; see §9.3 |
| Legacy single-DeBERTa GPU latency/throughput | **modelled** - checkpoint is not in this package and no GPU is available here |
| Latest Qwen + DeBERTa ensemble latency, throughput and cost/1k | **not measured or priced**; export weights and repeat deployment/load tests before quoting |
| AWS bill | **modelled** from list prices |
| Free Codespaces/Cloudflare/Actions demo cost | **$0.00 within the free quota**; no card or paid plan used |
| 99.9 % availability | **design target**, not measured; the temporary Codespaces demo has no SLA |

The repository ships a TF-IDF primary so the default configuration runs without
the missing checkpoint. Setting `PRIMARY_KIND=deberta` and placing the Colab
checkpoint in `models/deberta_cons_l1.0/` switches to the GPU configuration
without code changes.
`scripts/export_deberta.py` documents the export layout.

---

## 13. Reproduction

```bash
# install and test
pip install -e ".[dev]"
pytest -q

# run the service (default configuration)
PRIMARY_KIND=tfidf \
PRIMARY_PATH=models/tfidf_directional.joblib \
FALLBACK_KIND=heuristic \
CACHE_ENABLED=false \
ADMIN_TOKEN=demo-admin \
uvicorn pairsense.app:app --host 0.0.0.0 --port 8000

# capacity staircase
powershell -ExecutionPolicy Bypass -File loadtest/run_stages.ps1 \
  -Tag capacity_nocache -Users "25,50,100,150,200,250,300" -Duration 60
python loadtest/analyze_results.py --prefix capacity_nocache --p95-ms 500

# failure drill
curl -X POST localhost:8000/admin/model -H 'X-Admin-Token: demo-admin' \
  -H 'content-type: application/json' -d '{"primary_enabled": false}'
powershell -ExecutionPolicy Bypass -File loadtest/run_stages.ps1 \
  -Tag failure -Users "25,50,100" -Duration 30 -ExpectFallback

# documents
python scripts/make_architecture.py
python scripts/build_docs.py
```

---

## 14. Limitations and next steps

1. **The live cloud demo is not production.** It runs on a free 2-core GitHub
   Codespace behind a free Cloudflare Quick Tunnel. The tunnel URL is ephemeral,
   the workspace has no SLA, and the measured external ceiling is 300 users; 350
   users already misses p95. The AWS VM/Kubernetes paths remain the production
   design.
2. **No DeBERTa checkpoint** in this package (`ZIP_INCLUDE_WEIGHTS=false`).
   GPU latency and cost are modelled. The first follow-up is to export the Colab
   checkpoint and replace the modelled GPU numbers with measured ones.
3. **Local load generator co-located** with the service; the cloud run used a
   separate runner and is the better external number. Re-measure on the target
   production topology before quoting capacity to customers.
4. **Single-node Redis** in the Compose path; the K8s path uses a managed,
   multi-AZ cache.
5. **No formal privacy review**: the API receives customer text. Production
   should add per-tenant retention controls and a DPA before handling sensitive
   data.

