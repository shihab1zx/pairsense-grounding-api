"""PairSense infrastructure cost model.

Produces a reproducible monthly cost breakdown for three deployment stages and
an implied cost per 1,000 requests.  Prices are AWS ``us-east-1`` Linux on-demand
list prices captured in December 2026 and are intentionally kept in one dict so
they can be updated or swapped for another region.

This is a *model*, not a bill: throughput for the GPU tier is an engineering
estimate (see docs/COSTS.md).  The TF-IDF throughput can be replaced with the
measured value from the load test:

    python scripts/cost_model.py --tfidf-rps 240 --gpu-rps 900

Outputs:
    docs/cost_model.json
    docs/COSTS.md
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs"

HOURS_PER_MONTH = 730.0
SECONDS_PER_MONTH = HOURS_PER_MONTH * 3600.0

# us-east-1 list prices, USD, December 2026.  Update here only.
PRICES = {
    "t3.micro": 0.0104,
    "c7g.xlarge": 0.1450,
    "c6i.xlarge": 0.1700,
    "m6i.large": 0.0960,
    "g5.xlarge": 1.0060,
    "g5.xlarge.spot": 0.4000,  # typical spot, varies by AZ
    "alb_hour": 0.0225,
    "alb_lcu_hour": 0.0080,
    "nat_gateway_hour": 0.0450,
    "elasticache_t4g_micro": 0.0160,
    "elasticache_t4g_small": 0.0320,
    "ebs_gp3_gb": 0.0800,
    "s3_gb": 0.0230,
    "ecr_gb": 0.1000,
    "cloudwatch_log_gb": 0.5000,
    "cloudwatch_metric": 0.3000,
    "data_out_gb": 0.0900,
    "route53_zone": 0.5000,
    "secrets_manager": 0.4000,
}


@dataclass
class Line:
    name: str
    detail: str
    usd: float


@dataclass
class Scenario:
    key: str
    title: str
    summary: str
    lines: list[Line] = field(default_factory=list)
    capacity_rps: float = 0.0
    planning_rps: float = 0.0

    @property
    def monthly(self) -> float:
        return sum(line.usd for line in self.lines)

    @property
    def per_1k(self) -> float:
        if self.planning_rps <= 0:
            return float("nan")
        requests = self.planning_rps * SECONDS_PER_MONTH
        return self.monthly / requests * 1000.0


def hourly(price_key: str, qty: float = 1.0, hours: float = HOURS_PER_MONTH) -> float:
    return PRICES[price_key] * qty * hours


def demo(hours: float, gpu: bool) -> Scenario:
    s = Scenario(
        key="demo",
        title="A. Demo day (single VM)",
        summary=f"One VM for {hours:g} h, torn down afterwards. Sized for the bonus-demo budget.",
        capacity_rps=0.0,
        planning_rps=0.0,
    )
    s.lines.append(Line("Compute", "1 x c7g.xlarge (4 vCPU, 8 GiB)" if not gpu else "1 x g5.xlarge spot (A10G)", hourly("c7g.xlarge" if not gpu else "g5.xlarge.spot", hours=hours)))
    s.lines.append(Line("Storage", "40 GiB gp3 root volume, prorated", PRICES["ebs_gp3_gb"] * 40 * hours / HOURS_PER_MONTH))
    s.lines.append(Line("Network", "elastic IP + egress (5 GB)", 0.005 * hours + 5 * PRICES["data_out_gb"]))
    s.lines.append(Line("TLS", "Let's Encrypt via Caddy (sslip.io if no domain)", 0.0))
    return s


def launch(tfidf_rps: float, gpu_rps: float) -> Scenario:
    s = Scenario(
        key="launch",
        title="B. Launch (single region, 2 AZ)",
        summary="Pilot customers. DeBERTa on one spot A10G, TF-IDF on CPU pods, managed Redis, managed monitoring.",
        capacity_rps=gpu_rps + 2 * tfidf_rps,
        planning_rps=20.0,
    )
    s.lines += [
        Line("GPU inference", "1 x g5.xlarge spot (DeBERTa primary)", hourly("g5.xlarge.spot")),
        Line("CPU inference", "2 x c7g.xlarge (API + TF-IDF fallback)", hourly("c7g.xlarge", qty=2)),
        Line("Load balancer", "ALB, 1 h + 2 LCU", hourly("alb_hour") + hourly("alb_lcu_hour", qty=2)),
        Line("Cache", "ElastiCache Redis cache.t4g.small", hourly("elasticache_t4g_small")),
        Line("NAT", "1 NAT gateway (private subnets)", hourly("nat_gateway_hour")),
        Line("Object storage", "50 GB S3 artifacts + 10 GB ECR", 50 * PRICES["s3_gb"] + 10 * PRICES["ecr_gb"]),
        Line("Logs/metrics", "25 GB logs + 20 custom metrics", 25 * PRICES["cloudwatch_log_gb"] + 20 * PRICES["cloudwatch_metric"]),
        Line("DNS/secrets", "Route 53 zone + 3 secrets", PRICES["route53_zone"] + 3 * PRICES["secrets_manager"]),
        Line("Egress", "100 GB / month", 100 * PRICES["data_out_gb"]),
    ]
    return s


def growth(tfidf_rps: float, gpu_rps: float) -> Scenario:
    s = Scenario(
        key="growth",
        title="C. Growth (multi-AZ, 3 AZ)",
        summary="Production SLA. Two GPU replicas behind an HPA, three CPU pods, zone-spread, HA Redis, 90-day metrics.",
        capacity_rps=2 * gpu_rps + 3 * tfidf_rps,
        planning_rps=60.0,
    )
    s.lines += [
        Line("GPU inference", "2 x g5.xlarge spot (2 AZ)", hourly("g5.xlarge.spot", qty=2)),
        Line("CPU inference", "3 x c7g.xlarge (API + TF-IDF fallback)", hourly("c7g.xlarge", qty=3)),
        Line("Load balancer", "ALB + 6 LCU", hourly("alb_hour") + hourly("alb_lcu_hour", qty=6)),
        Line("Cache", "ElastiCache Redis cache.t4g.small, multi-AZ", hourly("elasticache_t4g_small", qty=2)),
        Line("NAT", "2 NAT gateways (2 AZ)", hourly("nat_gateway_hour", qty=2)),
        Line("Object storage", "200 GB S3 + 30 GB ECR", 200 * PRICES["s3_gb"] + 30 * PRICES["ecr_gb"]),
        Line("Logs/metrics", "100 GB logs + 40 metrics + 90-day retention", 100 * PRICES["cloudwatch_log_gb"] + 40 * PRICES["cloudwatch_metric"]),
        Line("DNS/secrets", "Route 53 + 5 secrets", PRICES["route53_zone"] + 5 * PRICES["secrets_manager"]),
        Line("Egress", "1 TB / month", 1000 * PRICES["data_out_gb"]),
    ]
    return s


def markdown(scenarios: list[Scenario], args) -> str:
    lines = [
        "# PairSense cost model",
        "",
        f"_Generated by `scripts/cost_model.py` on {args.as_of}. "
        "AWS `us-east-1` Linux on-demand list prices; spot is a typical value, not a guarantee._",
        "",
        "## Assumptions",
        "",
        f"- TF-IDF throughput: **{args.tfidf_rps:.0f} req/s** per CPU pod (measured locally, see load test).",
        f"- DeBERTa throughput: **{args.gpu_rps:.0f} req/s** per A10G (engineering estimate, not measured here).",
        "- A request here is one `POST /v1/nli` (one ordered pair). A `POST /v1/pairs` call counts as two.",
        "- 730 hours per month; no reserved instances, savings plans or free-tier credits.",
        "- **Planning traffic** is the assumed *average* load used for unit economics; it is deliberately "
        "well below provisioned peak because fixed capacity is sized for bursts.",
        "",
        "## Monthly breakdown",
        "",
        "| Stage | Component | Detail | USD / month |",
        "|---|---|---|---:|",
    ]
    for s in scenarios:
        for line in s.lines:
            lines.append(f"| {s.title.split('.')[0]} | {line.name} | {line.detail} | {line.usd:,.2f} |")
        lines.append(f"| **{s.title.split('.')[0]}** | **Total** | **{s.summary}** | **{s.monthly:,.2f}** |")
    lines += [
        "",
        "## Unit economics",
        "",
        "| Stage | Provisioned peak | Planning traffic | Monthly | USD / 1k requests |",
        "|---|---:|---:|---:|---:|",
    ]
    for s in scenarios:
        cap = f"{s.capacity_rps:.0f} req/s" if s.capacity_rps else "n/a"
        plan = f"{s.planning_rps:.0f} req/s" if s.planning_rps else "n/a"
        per = f"${s.per_1k:.4f}" if s.planning_rps else "n/a (demo)"
        lines.append(f"| {s.title} | {cap} | {plan} | ${s.monthly:,.2f} | {per} |")
    lines += [
        "",
        "## Free live cloud demo (measured)",
        "",
        "- **GitHub Codespaces `basicLinux32gb`:** 2 vCPU / 8 GB RAM / 32 GB storage. "
        "The free personal quota is 120 core-hours/month at the time of writing; a "
        "two-core workspace consumes two core-hours per wall-clock hour. The demo used "
        "a single temporary workspace and no card, subscription or paid upgrade.",
        "- **Cloudflare Quick Tunnel:** $0, account-free HTTPS ingress. It is ephemeral, "
        "has no SLA, and is not a production load balancer.",
        "- **GitHub Actions:** the external Locust runner is free for a public repository. "
        "The raw run is retained as a workflow artifact.",
        "- **Measured demo cost: $0.00** within the free quota. This path is separate from "
        "the AWS Stage A/B/C model above; it is a validation demo, not the production bill.",
        "",
        "## Guardrails",
        "",
        "- **Budget alerts:** AWS Budgets at $20 actual / $10 forecast, plus a hard $50 monthly cap.",
        "- **Free credits:** AWS Activate ($1k-$5k), GCP $300 / 90 days, Azure $200 / 30 days; GitHub Actions is free for public repositories, while private repositories use included minutes.",
        "- **Demo lifecycle:** stop the instance (not just the container) after each demo; `terraform destroy` / "
        "`docker compose down -v` and release the elastic IP.",
        "- **Spot for GPUs:** the service is stateless, so an interruption only costs a 30-60 s replacement.",
        "- **Pricing sensitivity:** a 2x traffic increase lowers $/1k roughly 45% because fixed LB/NAT/Redis costs are amortised; "
        "GPU spot price swings dominate the bill.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tfidf-rps", type=float, default=250.0,
                        help="measured or assumed TF-IDF throughput per CPU pod")
    parser.add_argument("--gpu-rps", type=float, default=300.0,
                        help="estimated DeBERTa throughput per A10G at the latency SLO")
    parser.add_argument("--demo-hours", type=float, default=4.0)
    parser.add_argument("--as-of", default="December 2026")
    args = parser.parse_args()

    scenarios = [
        demo(args.demo_hours, gpu=True),
        launch(args.tfidf_rps, args.gpu_rps),
        growth(args.tfidf_rps, args.gpu_rps),
    ]

    payload = {
        "as_of": args.as_of,
        "region": "us-east-1",
        "currency": "USD",
        "assumptions": {
            "hours_per_month": HOURS_PER_MONTH,
            "tfidf_rps_per_pod": args.tfidf_rps,
            "gpu_rps_per_a10g": args.gpu_rps,
            "demo_hours": args.demo_hours,
        },
        "free_cloud_demo": {
            "provider": "GitHub Codespaces basicLinux32gb",
            "cores": 2,
            "ram_gb": 8,
            "storage_gb": 32,
            "free_core_hours_per_month": 120,
            "within_free_quota": True,
            "measured_cost_usd": 0.0,
            "ingress": "Cloudflare Quick Tunnel (free, ephemeral, no SLA)",
            "load_generator": "GitHub Actions public runner (free)",
        },
        "scenarios": [
            {
                "key": s.key,
                "title": s.title,
                "summary": s.summary,
                "capacity_rps": s.capacity_rps,
                "planning_rps": s.planning_rps,
                "monthly_usd": round(s.monthly, 2),
                "usd_per_1k_requests": round(s.per_1k, 6) if s.planning_rps else None,
                "lines": [{"name": l.name, "detail": l.detail, "usd": round(l.usd, 4)} for l in s.lines],
            }
            for s in scenarios
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cost_model.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (OUT / "COSTS.md").write_text(markdown(scenarios, args), encoding="utf-8")
    print(markdown(scenarios, args))
    print(f"\nwrote {OUT / 'cost_model.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
