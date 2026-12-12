"""TF-IDF directional feature bundle.

This is a faithful, importable copy of the feature engineering used in the
team's Colab notebook (``fit_bundle`` / ``transform_bundle``), so the deployed
fallback model is the exact model that produced the reported dev scores.

Feature set ``directional`` = [X1 | X2 | X1-X2 | tfidf(tokens only in t1) |
tfidf(tokens only in t2) | dense directional features].
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Iterable, Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MaxAbsScaler

from .labels import LABEL2ID, LABELS

TOKEN_PATTERN = r"\w+|[^\w\s]"


def clean_text(value: str) -> str:
    """NFC-normalise and collapse whitespace (same rule as the notebook)."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", value)).strip()


def tokens(value: str) -> list[str]:
    return re.findall(TOKEN_PATTERN, value.lower())


def _diff_strings(text1: Sequence[str], text2: Sequence[str]) -> tuple[list[str], list[str]]:
    only1: list[str] = []
    only2: list[str] = []
    for a, b in zip(text1, text2):
        ta, tb = tokens(a), tokens(b)
        sa, sb = set(ta), set(tb)
        only1.append(" ".join(w for w in ta if w not in sb))
        only2.append(" ".join(w for w in tb if w not in sa))
    return only1, only2


def dense_features(text1: Sequence[str], text2: Sequence[str]) -> np.ndarray:
    rows = []
    for a, b in zip(text1, text2):
        ta, tb = tokens(a), tokens(b)
        sa, sb = set(ta), set(tb)
        inter, union = len(sa & sb), max(1, len(sa | sb))
        rows.append(
            [
                len(ta),
                len(tb),
                len(ta) - len(tb),
                math.log((len(ta) + 1) / (len(tb) + 1)),
                float(sb <= sa),
                float(sa <= sb),
                float(sa == sb),
                inter / union,
                len(sa - sb),
                len(sb - sa),
                (len(a) - len(b)) / max(1, len(a) + len(b)),
                float(b.lower() in a.lower()),
                float(a.lower() in b.lower()),
            ]
        )
    return np.asarray(rows, dtype=float)


def fit_bundle(featset: str, text1: Iterable[str], text2: Iterable[str]) -> dict:
    text1, text2 = list(text1), list(text2)
    bundle: dict = {
        "featset": featset,
        "v_all": TfidfVectorizer(
            token_pattern=TOKEN_PATTERN,
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
        ),
    }
    bundle["v_all"].fit(text1 + text2)
    if featset == "directional":
        only1, only2 = _diff_strings(text1, text2)
        bundle["v_o1"] = TfidfVectorizer(
            token_pattern=r"\S+", lowercase=False, ngram_range=(1, 2), sublinear_tf=True
        ).fit(only1)
        bundle["v_o2"] = TfidfVectorizer(
            token_pattern=r"\S+", lowercase=False, ngram_range=(1, 2), sublinear_tf=True
        ).fit(only2)
        bundle["scaler"] = MaxAbsScaler().fit(dense_features(text1, text2))
    elif featset != "bag_concat":
        raise ValueError(f"Unknown featset {featset!r}")
    return bundle


def transform_bundle(bundle: dict, text1: Iterable[str], text2: Iterable[str]) -> sparse.csr_matrix:
    text1, text2 = list(text1), list(text2)
    x1 = bundle["v_all"].transform(text1)
    x2 = bundle["v_all"].transform(text2)
    if bundle["featset"] == "bag_concat":
        return sparse.hstack([x1, x2]).tocsr()
    only1, only2 = _diff_strings(text1, text2)
    dense = sparse.csr_matrix(bundle["scaler"].transform(dense_features(text1, text2)))
    return sparse.hstack(
        [x1, x2, x1 - x2, bundle["v_o1"].transform(only1), bundle["v_o2"].transform(only2), dense]
    ).tocsr()


def bundle_predict_proba(bundle: dict, text1: Iterable[str], text2: Iterable[str]) -> np.ndarray:
    proba = bundle["clf"].predict_proba(transform_bundle(bundle, text1, text2))
    if list(bundle["clf"].classes_) != list(range(len(LABELS))):
        raise RuntimeError(f"Unexpected class order: {bundle['clf'].classes_}")
    return proba


def fit_classifier(
    featset: str,
    text1: Sequence[str],
    text2: Sequence[str],
    labels: Sequence[int],
    *,
    C: float,
) -> dict:
    bundle = fit_bundle(featset, text1, text2)
    bundle["clf"] = LogisticRegression(C=C, max_iter=3000).fit(
        transform_bundle(bundle, text1, text2), labels
    )
    return bundle


def labels_to_ids(labels: Iterable[str]) -> np.ndarray:
    return np.asarray([LABEL2ID[label] for label in labels], dtype=int)
