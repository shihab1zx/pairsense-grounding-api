"""Official DiCo-NLI metrics, re-implemented for offline checks.

Matches ``evaluation_functions/metrics.py`` exactly:
  * weighted F1 over the four labels
  * SoftCons over reference reversible pairs
  * HardCons over the same pairs
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .labels import LABELS, REVERSIBLE_LABELS, reverse_label


def reversible_pairs(reference: pd.DataFrame) -> list[tuple[str, str, str, str]]:
    """Return (first_id, second_id, first_label, second_label) for each pair."""
    index = {row.instance_id: row for row in reference.itertuples()}
    seen: set[str] = set()
    pairs = []
    for row in reference.itertuples():
        if row.instance_id in seen:
            continue
        reverse_id = getattr(row, "reverse_pair_id", "") or ""
        if reverse_id and reverse_id in index:
            other = index[reverse_id]
            pairs.append((row.instance_id, other.instance_id, row.label, other.label))
            seen.update({row.instance_id, other.instance_id})
    return pairs


def evaluate(reference: pd.DataFrame, predictions: Mapping[str, str]) -> dict:
    ids = list(reference.instance_id)
    gold = list(reference.label)
    pred = [predictions[i] for i in ids]
    pairs = reversible_pairs(reference)
    soft = hard = 0
    for first, second, first_gold, second_gold in pairs:
        p1, p2 = predictions[first], predictions[second]
        if p1 in REVERSIBLE_LABELS and p2 == reverse_label(p1):
            soft += 1
        if p1 == first_gold and p2 == second_gold:
            hard += 1
    return {
        "weighted_f1": float(f1_score(gold, pred, labels=list(LABELS), average="weighted", zero_division=0)),
        "soft_cons": soft / len(pairs) if pairs else 0.0,
        "hard_cons": hard / len(pairs) if pairs else 0.0,
        "reversible_pairs": len(pairs),
        "accuracy": float(np.mean(np.asarray(gold) == np.asarray(pred))),
    }


def symmetrize(p: np.ndarray, q: np.ndarray, mode: str) -> np.ndarray:
    """Apply reversal-aware decoding to one pair or a batch of pairs.

    ``p`` and ``q`` are probabilities for ``(text1, text2)`` and
    ``(text2, text1)``.  The final axis is always the label axis, so the
    function works for both a single ``(4,)`` vector and a ``(n, 4)`` batch.
    """
    from .labels import REV_PERM

    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    if p.shape != q.shape:
        raise ValueError(f"p and q must have the same shape, got {p.shape} and {q.shape}")
    if p.ndim not in (1, 2):
        raise ValueError(f"p and q must be 1-D or 2-D, got {p.ndim}-D arrays")
    if p.shape[-1] != len(LABELS):
        raise ValueError(
            f"label axis must have {len(LABELS)} entries, got {p.shape[-1]}"
        )
    if mode == "none":
        return p

    q_rev = np.take(q, list(REV_PERM), axis=-1)
    if mode == "symmetric_neg":
        out = 0.5 * (p + q_rev)
    elif mode == "reversible_only":
        out = p.copy()
        rev_ids = [LABELS.index(label) for label in REVERSIBLE_LABELS]
        out[..., rev_ids] = 0.5 * (p[..., rev_ids] + q_rev[..., rev_ids])
    else:
        raise ValueError(f"unknown decoding mode {mode!r}")

    return out / out.sum(axis=-1, keepdims=True)
