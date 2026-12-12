"""Quality of each rung of the fallback ladder on the official dev split.

The API's resilience story is "a request always gets a label".  This script
quantifies what that label is worth when a tier is missing, so the design
document can state the quality cost of each degradation step instead of only
the availability benefit.

Usage:
    python scripts/fallback_report.py
Outputs:
    evidence/fallback_report.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pairsense.evaluation import evaluate, symmetrize  # noqa: E402
from pairsense.features import clean_text, transform_bundle  # noqa: E402
from pairsense.labels import LABELS  # noqa: E402
from pairsense.models import HeuristicTier  # noqa: E402


def tfidf_probs(bundle, t1: pd.Series, t2: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    p = bundle["clf"].predict_proba(transform_bundle(bundle, t1, t2))
    q = bundle["clf"].predict_proba(transform_bundle(bundle, t2, t1))
    return p, q


def heuristic_probs(t1: pd.Series, t2: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    tier = HeuristicTier()
    p = tier.predict_proba(list(t1), list(t2))
    q = tier.predict_proba(list(t2), list(t1))
    return p, q


def main() -> int:
    dev = pd.read_csv(
        ROOT / "data" / "dev_track1.csv", dtype=str, keep_default_na=False, na_filter=False,
        encoding="utf-8-sig",
    )
    reference = pd.read_csv(
        ROOT / "data" / "dev_track1_reference.csv", dtype=str, keep_default_na=False, na_filter=False,
    )
    t1, t2 = dev.text1.map(clean_text), dev.text2.map(clean_text)
    ids = dict(zip(dev.instance_id, range(len(dev))))

    bundle = joblib.load(ROOT / "models" / "tfidf_directional.joblib")
    systems = {
        "tfidf_directional": tfidf_probs(bundle, t1, t2),
        "lexical_heuristic": heuristic_probs(t1, t2),
    }

    report: dict = {
        "dev_rows": int(len(dev)),
        "reversible_pairs": None,
        "systems": {},
        "note": (
            "Scores are on the official Track 1 dev split. 'none' is the raw directional "
            "model; 'reversible_only' is the production decoding; 'symmetric_neg' is the "
            "NEG<->NEG ablation used by the TF-IDF report."
        ),
    }
    for name, (p, q) in systems.items():
        report["systems"][name] = {}
        for mode in ("none", "reversible_only", "symmetric_neg"):
            probs = symmetrize(p, q, mode)
            labels = [LABELS[i] for i in probs.argmax(1)]
            metrics = evaluate(reference, dict(zip(dev.instance_id, labels)))
            report["systems"][name][mode] = {k: round(v, 6) if isinstance(v, float) else v
                                             for k, v in metrics.items()}
            report["reversible_pairs"] = metrics["reversible_pairs"]

    out = ROOT / "evidence" / "fallback_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
