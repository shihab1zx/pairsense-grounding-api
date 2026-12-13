"""Turn raw Locust stage CSVs into the numbers and charts used in the report.

Usage:
  python loadtest/analyze_results.py --dir evidence/loadtest --prefix capacity `
      --p95-ms 500 --max-error-rate 0.01 --hourly-usd 0.0
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _float(row: dict, *names: str) -> float:
    for name in names:
        if name in row and row[name] not in ("", None):
            try:
                return float(row[name])
            except ValueError:
                continue
    return 0.0


def read_stage(path: Path) -> dict | None:
    match = re.search(r"_u(\d+)", path.stem)
    if not match:
        return None
    users = int(match.group(1))
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    aggregated = next((row for row in rows if row.get("Name") == "Aggregated"), None)
    if aggregated is None and rows:
        aggregated = rows[0]
    if aggregated is None:
        return None
    requests = _float(aggregated, "Request Count")
    failures = _float(aggregated, "Failure Count")
    return {
        "users": users,
        "requests": int(requests),
        "failures": int(failures),
        "error_rate": (failures / requests) if requests else 0.0,
        "rps": _float(aggregated, "Requests/s"),
        "p50_ms": _float(aggregated, "Median Response Time", "50%"),
        "p95_ms": _float(aggregated, "95%"),
        "p99_ms": _float(aggregated, "99%"),
        "avg_ms": _float(aggregated, "Average Response Time"),
        "max_ms": _float(aggregated, "Max Response Time"),
        "raw": path.name,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="evidence/loadtest")
    parser.add_argument("--prefix", default="capacity")
    parser.add_argument("--p95-ms", type=float, default=500.0)
    parser.add_argument("--max-error-rate", type=float, default=0.01)
    parser.add_argument("--hourly-usd", type=float, default=0.0, help="instance price for cost per 1k")
    parser.add_argument(
        "--title",
        default="PairSense Grounding API - local capacity evidence",
        help="dashboard title (use a cloud-specific title for deployed runs)",
    )
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    folder = Path(args.dir)
    stages = [s for p in sorted(folder.glob(f"{args.prefix}_u*_stats.csv")) if (s := read_stage(p))]
    stages.sort(key=lambda s: s["users"])
    if not stages:
        raise SystemExit(f"no {args.prefix}_u*_stats.csv in {folder}")

    sustained = [
        s
        for s in stages
        if s["p95_ms"] <= args.p95_ms and s["error_rate"] < args.max_error_rate
    ]
    best = sustained[-1] if sustained else None
    if best and args.hourly_usd > 0 and best["rps"] > 0:
        best["usd_per_1k_requests"] = args.hourly_usd / 3600.0 / best["rps"] * 1000.0
    else:
        best = dict(best) if best else None
        if best:
            best["usd_per_1k_requests"] = None

    out_dir = Path(args.out) if args.out else folder
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{args.prefix}_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["users", "requests", "failures", "error_rate", "rps", "p50_ms", "p95_ms", "p99_ms", "avg_ms", "max_ms", "usd_per_1k_requests", "raw"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(stages)
    payload = {
        "prefix": args.prefix,
        "thresholds": {"p95_ms": args.p95_ms, "max_error_rate": args.max_error_rate},
        "max_sustained_users": best["users"] if best else 0,
        "at_stage": best,
        "stages": stages,
    }
    (out_dir / f"{args.prefix}_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    users = [s["users"] for s in stages]
    passing = [s for s in stages if s["p95_ms"] <= args.p95_ms and s["error_rate"] < args.max_error_rate]
    failing = [s for s in stages if s not in passing]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    axes = axes.ravel()

    def mark_bands(ax):
        if passing:
            ax.axvspan(0, max(s["users"] for s in passing) * 1.06, color="#2a9d8f", alpha=0.06)
        if failing:
            ax.axvspan(min(s["users"] for s in failing) * 0.94, max(users) * 1.06,
                       color="#e76f51", alpha=0.05)

    axes[0].plot(users, [s["p50_ms"] for s in stages], marker="o", label="p50", color="#264653")
    axes[0].plot(users, [s["p95_ms"] for s in stages], marker="o", label="p95", color="#e9c46a")
    axes[0].plot(users, [s["p99_ms"] for s in stages], marker="o", label="p99", color="#e76f51")
    axes[0].axhline(args.p95_ms, color="red", linestyle="--", label=f"p95 SLO {args.p95_ms:.0f} ms")
    mark_bands(axes[0])
    axes[0].set_xlim(0, max(users) * 1.06)
    axes[0].set_title("Latency vs concurrent users")
    axes[0].set_xlabel("concurrent Locust users")
    axes[0].set_ylabel("ms")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(users, [s["rps"] for s in stages], marker="o", color="#2a9d8f")
    mark_bands(axes[1])
    axes[1].set_xlim(0, max(users) * 1.06)
    axes[1].set_title("Throughput vs concurrent users")
    axes[1].set_xlabel("concurrent Locust users")
    axes[1].set_ylabel("requests / s")
    axes[1].grid(alpha=0.3)

    axes[2].plot(users, [100 * s["error_rate"] for s in stages], marker="o", color="#e76f51")
    axes[2].axhline(100 * args.max_error_rate, color="red", linestyle="--", label=f"error budget {100 * args.max_error_rate:.1f}%")
    axes[2].set_xlim(0, max(users) * 1.06)
    axes[2].set_ylim(-0.05, max(1.1, 100 * max(s["error_rate"] for s in stages) * 1.2))
    axes[2].set_title("Error rate vs concurrent users")
    axes[2].set_xlabel("concurrent Locust users")
    axes[2].set_ylabel("% failed")
    axes[2].grid(alpha=0.3)
    axes[2].legend()

    axes[3].axis("off")
    lines = [
        "PairSense load test",
        f"stages: {', '.join(str(u) for u in users)} users",
        f"p95 SLO: {args.p95_ms:.0f} ms   max errors: {100 * args.max_error_rate:.1f}%",
        "",
        f"MAX SUSTAINED: {best['users'] if best else 0} concurrent users",
    ]
    if best:
        lines += [
            f"  throughput : {best['rps']:.1f} req/s",
            f"  p95        : {best['p95_ms']:.0f} ms",
            f"  error rate : {100 * best['error_rate']:.2f}%",
        ]
        if best.get("usd_per_1k_requests") is not None:
            lines.append(f"  compute    : ${best['usd_per_1k_requests']:.4f} / 1k requests")
    lines += ["", "green band: within SLO   red band: above SLO"]
    lines += [f"evidence: {args.prefix}_summary.csv + raw Locust CSVs"]
    axes[3].text(0.0, 0.95, "\n".join(lines), va="top", fontsize=11, family="monospace")

    fig.suptitle(args.title, fontsize=14)
    fig.tight_layout()
    fig.savefig(out_dir / f"{args.prefix}_dashboard.png", dpi=160)
    print(json.dumps({k: payload[k] for k in ("max_sustained_users", "at_stage")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
