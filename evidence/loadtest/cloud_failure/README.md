# Cloud failure drill

External Locust run from GitHub Actions (run `49054281653`) against the live
Cloudflare URL while the primary tier was disabled. Stages: 25, 50, 100, 200 and
300 users, 45 s each, with `EXPECT_FALLBACK=1`.

Result:

- 300 users: 21,007 requests, 467.5 req/s, p50 150 ms, p95 320 ms,
  p99 410 ms, **0 failures (0.00 % errors)**.
- All stages: **0 failures**, 0 primary predictions.
- Prometheus deltas: `tfidf` 0, `heuristic` +106,971.
- `/readyz` returned `x-model-degraded: 1`; primary was restored afterwards.

The raw Stats, history, failures and exceptions CSVs are unchanged. The cleaned
counter/readiness excerpt is in `evidence/cloud/failure_verification.txt`; the
full log is attached to the workflow run.
