"""Train / evaluate the TF-IDF directional fallback on Track 1.

The feature pipeline and cross-validation protocol are copied from the team's
Colab notebook, so the exported artifact reproduces the reported scores.

Usage (from the repository root):
    python scripts/train_tfidf.py
    python scripts/train_tfidf.py --quick --report evidence/tfidf_dev_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pairsense.evaluation import evaluate, symmetrize  # noqa: E402
from pairsense.features import clean_text, fit_classifier, fit_bundle, transform_bundle  # noqa: E402
from pairsense.labels import LABEL2ID, LABELS  # noqa: E402

C_GRID = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False, encoding="utf-8-sig")
    df["text1_clean"] = df.text1.map(clean_text)
    df["text2_clean"] = df.text2.map(clean_text)
    df["label_id"] = df.label.map(LABEL2ID).astype(int)
    return df


def select_c(train: pd.DataFrame, quick: bool) -> tuple[float, list[dict]]:
    grid = [0.3, 3.0] if quick else C_GRID
    folds = 3 if quick else 5
    rows = []
    for C in grid:
        scores = []
        for tr, va in GroupKFold(n_splits=folds).split(train.text1_clean, train.label_id, train.pair_id):
            bundle = fit_bundle("directional", train.text1_clean.iloc[tr], train.text2_clean.iloc[tr])
            from sklearn.linear_model import LogisticRegression

            bundle["clf"] = LogisticRegression(C=C, max_iter=3000).fit(
                transform_bundle(bundle, train.text1_clean.iloc[tr], train.text2_clean.iloc[tr]),
                train.label_id.iloc[tr],
            )
            pred = bundle["clf"].predict(
                transform_bundle(bundle, train.text1_clean.iloc[va], train.text2_clean.iloc[va])
            )
            from sklearn.metrics import f1_score

            scores.append(f1_score(train.label_id.iloc[va], pred, average="weighted"))
        rows.append({"C": C, "cv_weighted_f1": float(np.mean(scores)), "cv_std": float(np.std(scores))})
        print(f"  C={C:<5} cv_f1={rows[-1]['cv_weighted_f1']:.4f} +/- {rows[-1]['cv_std']:.4f}")
    best = max(rows, key=lambda r: (r["cv_weighted_f1"], -r["C"]))["C"]
    return best, rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default=str(ROOT / "data" / "train_track1.csv"))
    parser.add_argument("--dev", default=str(ROOT / "data" / "dev_track1.csv"))
    parser.add_argument("--reference", default=str(ROOT / "data" / "dev_track1_reference.csv"))
    parser.add_argument("--out", default=str(ROOT / "models" / "tfidf_directional.joblib"))
    parser.add_argument("--report", default=None)
    parser.add_argument("--quick", action="store_true", help="3 folds, C in {0.3, 3}")
    parser.add_argument("--C", type=float, default=None, help="skip CV and use this C")
    args = parser.parse_args()

    started = time.time()
    train, dev = load(Path(args.train)), load(Path(args.dev))
    reference = pd.read_csv(args.reference, dtype=str, keep_default_na=False, na_filter=False)
    print(f"train={len(train)} dev={len(dev)} pairs={dev.pair_id.nunique()}")

    if args.C is not None:
        best_c, cv_rows = args.C, []
        print(f"using C={best_c} (CV skipped)")
    else:
        print("group-aware CV on train (dev is never touched):")
        best_c, cv_rows = select_c(train, args.quick)
        print(f"selected C={best_c}")

    print("fitting final bundle ...")
    bundle = fit_classifier(
        "directional",
        train.text1_clean,
        train.text2_clean,
        train.label_id,
        C=best_c,
    )
    bundle["metadata"] = {
        "system": "tfidf_directional",
        "featset": "directional",
        "C": best_c,
        "seed": 42,
        "trained_rows": len(train),
        "labels": list(LABELS),
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out, compress=3)
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB)")

    # dev predictions for all three decoding modes
    p = bundle["clf"].predict_proba(transform_bundle(bundle, dev.text1_clean, dev.text2_clean))
    q = bundle["clf"].predict_proba(transform_bundle(bundle, dev.text2_clean, dev.text1_clean))
    report = {"system": "tfidf_directional", "C": best_c, "cv": cv_rows, "metrics": {}}
    for mode in ("none", "reversible_only", "symmetric_neg"):
        probs = symmetrize(p, q, mode)
        labels = [LABELS[i] for i in probs.argmax(1)]
        metrics = evaluate(reference, dict(zip(dev.instance_id, labels)))
        report["metrics"][mode] = metrics
        print(
            f"{mode:16s} weighted_f1={metrics['weighted_f1']:.4f} "
            f"soft={metrics['soft_cons']:.4f} hard={metrics['hard_cons']:.4f}"
        )

    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote {args.report}")
    print(f"elapsed {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
