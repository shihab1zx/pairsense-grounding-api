# Cloud capacity staircase

External Locust 2.48 run from a GitHub-hosted Ubuntu runner against the free
2-vCPU Codespace through the Cloudflare Quick Tunnel. Each stage ran for 45 s
with the same 60/20/15/5 mix as the local test; cache was off and the application
rate limit was 60,000 req/min.

| GitHub Actions run | Stages |
|---|---|
| `49052199505` | 5, 25, 50, 75, 100 users |
| `49052895528` | 150, 200, 250, 300 users |
| `49053401792` | 350, 400, 450, 500 users |

The stages were combined with `loadtest/analyze_results.py` into
`cloud_capacity_summary.csv/json` and `cloud_capacity_dashboard.png`.

**Maximum sustained at p95 < 500 ms and < 1 % errors: 300 users.**
At 300: 18,262 requests, 406.7 req/s, p50 240 ms, p95 470 ms, p99 650 ms,
13 failures (0.0712 %), all one-instant edge HTTP 429s. At 350 the p95 is
560 ms; 400+ also exceed the error budget because the inference queue returns
`503 inference queue full` and the edge returns `429`s.

The raw `cloud_capacity_u*_stats.csv`, `*_stats_history.csv`, failures and
exceptions files are retained unchanged; the summary is derived from them.
This is free demo evidence, not a production capacity guarantee.
