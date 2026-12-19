"""Official DiCo-NLI label set and reversal algebra (Track 1).

Kept dependency-free so it can be imported by the API, the trainer and the
load-test tooling without pulling in torch/transformers.
"""

from __future__ import annotations

LABELS: tuple[str, ...] = (
    "EQUIVALENCE",
    "FORWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT",
    "NEGATIVE_OTHER",
)

REVERSIBLE_LABELS: tuple[str, ...] = (
    "EQUIVALENCE",
    "FORWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT",
)

LABEL2ID: dict[str, int] = {label: i for i, label in enumerate(LABELS)}
ID2LABEL: dict[int, str] = {i: label for label, i in LABEL2ID.items()}

REVERSE_LABEL: dict[str, str] = {
    "EQUIVALENCE": "EQUIVALENCE",
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
}

# Permutation applied to a probability vector to obtain the distribution over
# the *reversed* pair. NEGATIVE_OTHER has no official reverse and is kept in
# place (only used for the clearly-labelled symmetric_neg ablation).
REV_PERM: tuple[int, ...] = tuple(
    LABEL2ID[REVERSE_LABEL[label]] if label in REVERSIBLE_LABELS else LABEL2ID[label]
    for label in LABELS
)

SHORT: dict[str, str] = {
    "EQUIVALENCE": "EQ",
    "FORWARD_ENTAILMENT": "FWD",
    "BACKWARD_ENTAILMENT": "BWD",
    "NEGATIVE_OTHER": "NEG",
}


def reverse_label(label: str) -> str:
    """Return the deterministic reverse of a reversible label.

    Raises:
        ValueError: if the label is not reversible.
    """
    if label not in REVERSE_LABEL:
        raise ValueError(f"Label {label!r} has no deterministic reverse.")
    return REVERSE_LABEL[label]
