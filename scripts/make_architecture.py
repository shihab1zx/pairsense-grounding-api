"""Render the PairSense deployment architecture diagram.

The diagram is generated from code so the document, README and slide deck all
share one source of truth.  It is laid out as the request path reads: clients on
the left, the edge and API in the middle, stateful cache and the model ladder on
the right, observability and release tooling underneath.

Usage:
    python scripts/make_architecture.py
Outputs:
    docs/architecture.png
    docs/architecture.svg
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs"
OUT.mkdir(parents=True, exist_ok=True)

# Palette
INK = "#1d2733"
BLUE = "#2f6feb"
BLUE_FILL = "#e8f0fe"
GREEN = "#1a7f5a"
GREEN_FILL = "#e6f4ef"
ORANGE = "#b45309"
ORANGE_FILL = "#fdf0e3"
GREY = "#5b6675"
GREY_FILL = "#f1f3f6"
PURPLE = "#6d4aff"
PURPLE_FILL = "#efeafe"

FIG_W, FIG_H = 14.2, 9.0


def box(ax, x, y, w, h, title, lines=(), *, edge=INK, fill="#ffffff", title_size=10.5,
        line_size=8.4, dashed=False, radius=0.8):
    patch = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.12,rounding_size={radius}",
        linewidth=1.4 if not dashed else 1.1,
        edgecolor=edge,
        facecolor=fill,
        linestyle="--" if dashed else "-",
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top",
            fontsize=title_size, fontweight="bold", color=INK, zorder=3)
    if lines:
        ax.text(x + w / 2, y + h - 4.2, "\n".join(lines), ha="center", va="top",
                fontsize=line_size, color=INK, linespacing=1.5, zorder=3)
    return patch


def arrow(ax, p1, p2, *, color=BLUE, style="-|>", lw=1.6, dashed=False, rad=0.0,
          label=None, label_offset=(0, 0), label_size=7.6):
    ax.add_patch(FancyArrowPatch(
        p1, p2,
        arrowstyle=style,
        mutation_scale=14,
        linewidth=lw,
        color=color,
        linestyle="--" if dashed else "-",
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=2,
        shrinkB=2,
        zorder=1,
    ))
    if label:
        mx = (p1[0] + p2[0]) / 2 + label_offset[0]
        my = (p1[1] + p2[1]) / 2 + label_offset[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=label_size,
                color=color, backgroundcolor="white", zorder=4)


def badge(ax, x, y, number, color=BLUE):
    ax.add_patch(mpatches.Circle((x, y), 1.05, facecolor=color, edgecolor="white",
                                 linewidth=1.0, zorder=6))
    ax.text(x, y - 0.05, str(number), ha="center", va="center", fontsize=7.6,
            color="white", fontweight="bold", zorder=7)


def main() -> None:
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(0, 142)
    ax.set_ylim(0, 92)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(71, 89.6, "PairSense Grounding API - deployment architecture",
            ha="center", va="center", fontsize=16, fontweight="bold", color=INK)
    ax.text(71, 86.8,
            "FastAPI inference service on AWS  |  DeBERTa-v3 primary with a TF-IDF and lexical fallback ladder",
            ha="center", va="center", fontsize=9.2, color=GREY)

    # ---------------------------------------------------------------- clients
    box(ax, 1.5, 60.0, 21, 18.0, "Clients", edge=GREY, fill=GREY_FILL, title_size=10)
    ax.text(12, 73.6, "RAG / agent pipeline\n(claim grounding)", ha="center", va="top",
            fontsize=8.2, color=INK)
    ax.text(12, 67.9, "AI-observability\nplatform", ha="center", va="top",
            fontsize=8.2, color=INK)
    ax.text(12, 62.2, "offline eval / CI\nHTTPS + API key", ha="center", va="top",
            fontsize=8.0, color=INK)

    # ---------------------------------------------------------------- edge
    box(ax, 27.5, 62.5, 16.5, 13.5, "Caddy edge", edge=BLUE, fill=BLUE_FILL, title_size=9.6)
    ax.text(35.75, 71.7, "TLS / HTTP-2\nLet's Encrypt\nreverse proxy", ha="center",
            va="top", fontsize=7.8, color=INK)

    # ---------------------------------------------------------------- API
    box(ax, 49, 55.5, 35, 26.5, "pairsense-api  (FastAPI, N pods)",
        edge=BLUE, fill="#f7faff", title_size=10.2)
    ax.text(66.5, 76.6,
            "auth + per-key rate limit    request-ID + JSON logs\n"
            "/v1/nli    /v1/nli:batch    /v1/pairs    /readyz\n"
            "reversible_only consistency decoding\n"
            "ASGI micro-batcher (<= 32 pairs, 8 ms window)\n"
            "bounded queue (256) -> 503 backpressure\n"
            "per-tier circuit breakers (3 fails -> open 30 s)\n"
            "tier + latency attributed on every response",
            ha="center", va="top", fontsize=8.0, color=INK, linespacing=1.55)

    # ---------------------------------------------------------------- cache
    box(ax, 91, 69.0, 31, 14.5, "Cache (two level)", edge=GREEN, fill=GREEN_FILL, title_size=9.8)
    ax.text(106.5, 78.9,
            "Redis 7  (shared, TTL 1 h, LRU)\n"
            "in-process LRU when Redis is down",
            ha="center", va="top", fontsize=8.0, color=INK, linespacing=1.5)

    # ---------------------------------------------------------------- ladder
    box(ax, 91, 49.5, 31, 13.5, "1  DeBERTa-v3-base primary",
        ["SemEval-2027 Track 1 cons_l1.0", "GPU node (A10G)  |  fp16  |  warm"],
        edge=ORANGE, fill=ORANGE_FILL, title_size=9.6)
    box(ax, 91, 33.0, 31, 12.5, "2  TF-IDF fallback",
        ["CPU, always warm", "no GPU dependency"],
        edge=ORANGE, fill=ORANGE_FILL, title_size=9.6)
    box(ax, 91, 19.5, 31, 9.5, "3  Lexical heuristic",
        ["containment rules, cannot fail"],
        edge=ORANGE, fill=ORANGE_FILL, title_size=9.6)

    # ---------------------------------------------------------------- observability
    box(ax, 49, 35.5, 35, 13.5, "Observability",
        ["Prometheus scrape /metrics (15 s)", "Grafana: latency, batch size, tier mix,",
         "fallbacks, breaker state, queue depth", "Alertmanager -> pager + auto rollback"],
        edge=GREY, fill=GREY_FILL, title_size=9.4)

    # ---------------------------------------------------------------- registry
    box(ax, 49, 19.5, 35, 12.5, "Model registry / release",
        ["S3 artifact + sha256  |  GitHub Actions", "canary then rolling deploy"],
        edge=PURPLE, fill=PURPLE_FILL, title_size=9.4)

    # ---------------------------------------------------------------- control
    box(ax, 91, 3.0, 31, 12.5, "Operator control plane",
        ["POST /admin/model  (primary on/off)", "POST /admin/cache/clear", "runbook + on-call"],
        edge=GREY, fill=GREY_FILL, title_size=9.4)

    # ---------------------------------------------------------------- arrows
    arrow(ax, (22.5, 68.5), (27.5, 68.5), color=BLUE)
    badge(ax, 25.0, 70.4, 1)
    arrow(ax, (44.0, 68.5), (49.0, 68.5), color=BLUE)
    badge(ax, 46.5, 70.4, 2)

    # cache round-trip
    arrow(ax, (84.0, 74.5), (91.0, 74.5), color=GREEN, style="<|-|>")
    ax.text(87.5, 76.1, "get / set", ha="center", va="bottom", fontsize=7.4, color=GREEN)

    # API -> primary
    arrow(ax, (84.0, 65.0), (91.0, 58.0), color=ORANGE, rad=-0.12)
    ax.text(87.3, 63.3, "batch\npredict", ha="center", va="bottom", fontsize=7.4,
            color=ORANGE, linespacing=1.2)
    badge(ax, 86.2, 67.6, 3, color=ORANGE)

    # fallback chain
    arrow(ax, (106.5, 49.5), (106.5, 45.5), color=ORANGE, lw=1.8)
    ax.text(108.0, 47.5, "error / timeout / breaker", ha="left", va="center",
            fontsize=7.3, color=ORANGE)
    arrow(ax, (106.5, 33.0), (106.5, 29.0), color=ORANGE, lw=1.8)
    ax.text(108.0, 31.0, "last resort", ha="left", va="center", fontsize=7.3, color=ORANGE)

    # registry -> ladder (deployment-time)
    arrow(ax, (84.0, 30.5), (91.0, 51.0), color=PURPLE, dashed=True, lw=1.3, rad=-0.15)
    ax.text(86.0, 40.0, "pull weights\nat boot", ha="center", va="center", fontsize=7.3,
            color=PURPLE, backgroundcolor="white", linespacing=1.2, zorder=5)

    # API -> observability
    arrow(ax, (66.5, 55.5), (66.5, 49.0), color=GREY, dashed=True, lw=1.3)
    ax.text(67.8, 52.0, "metrics", ha="left", va="center", fontsize=7.4, color=GREY)

    # control -> ladder
    arrow(ax, (106.5, 15.5), (106.5, 19.5), color=GREY, dashed=True, lw=1.3)
    ax.text(108.0, 17.5, "toggle", ha="left", va="center", fontsize=7.4, color=GREY)

    # ---------------------------------------------------------------- legend
    legend_items = [
        (BLUE, "request path"),
        (GREEN, "stateful cache"),
        (ORANGE, "model tiers + fallback"),
        (PURPLE, "release pipeline"),
        (GREY, "observability / control"),
    ]
    x0 = 4.0
    for color, label in legend_items:
        ax.add_patch(mpatches.Rectangle((x0, 1.3), 1.5, 1.5, facecolor=color,
                                        edgecolor="none", zorder=3))
        ax.text(x0 + 2.2, 2.05, label, ha="left", va="center", fontsize=7.8, color=INK)
        x0 += 2.2 + len(label) * 1.55

    fig.text(0.5, 0.010,
             "Request lifecycle: 1 client -> edge  2 edge -> API  3 API -> cache -> batcher -> model ladder.  "
             "Any tier failure is isolated by a per-tier circuit breaker; the client always gets a label.",
             ha="center", va="bottom", fontsize=7.6, color=GREY)

    fig.tight_layout(rect=(0, 0.03, 1, 1))
    png = OUT / "architecture.png"
    svg = OUT / "architecture.svg"
    fig.savefig(png, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    print(f"wrote {png}")
    print(f"wrote {svg}")


if __name__ == "__main__":
    main()
