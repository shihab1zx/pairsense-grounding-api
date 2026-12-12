"""Unit tests for the label algebra, decoding and the fallback ladder."""

from __future__ import annotations

import numpy as np
import pytest

from pairsense.app import _cache_key, symmetrize
from pairsense.evaluation import symmetrize as batch_symmetrize
from pairsense.labels import LABELS, REV_PERM, REVERSIBLE_LABELS, reverse_label
from pairsense.models import CircuitBreaker, HeuristicTier, Ladder, Tier


def test_reversal_algebra():
    for label in REVERSIBLE_LABELS:
        assert reverse_label(reverse_label(label)) == label
    assert reverse_label("FORWARD_ENTAILMENT") == "BACKWARD_ENTAILMENT"
    with pytest.raises(ValueError):
        reverse_label("NEGATIVE_OTHER")


def test_rev_perm_swaps_only_directional_labels():
    perm = list(REV_PERM)
    assert perm[LABELS.index("EQUIVALENCE")] == LABELS.index("EQUIVALENCE")
    assert perm[LABELS.index("FORWARD_ENTAILMENT")] == LABELS.index("BACKWARD_ENTAILMENT")
    assert perm[LABELS.index("BACKWARD_ENTAILMENT")] == LABELS.index("FORWARD_ENTAILMENT")
    assert perm[LABELS.index("NEGATIVE_OTHER")] == LABELS.index("NEGATIVE_OTHER")


def _onehot(label: str) -> np.ndarray:
    return np.eye(len(LABELS))[LABELS.index(label)]


@pytest.mark.parametrize("label", ["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"])
def test_symmetrize_is_self_consistent_for_reversible_labels(label):
    p = 0.9 * _onehot(label) + 0.1 / len(LABELS)
    q = 0.9 * _onehot(reverse_label(label)) + 0.1 / len(LABELS)
    for mode in ("reversible_only", "symmetric_neg"):
        probs = symmetrize(p, q, mode)
        assert abs(probs.sum() - 1.0) < 1e-9
        assert LABELS[int(probs.argmax())] == label


def test_reversible_only_leaves_negative_other_untouched():
    p = np.array([0.2, 0.3, 0.1, 0.4])
    q = np.array([0.3, 0.1, 0.2, 0.4])
    out = symmetrize(p, q, "reversible_only")
    # NEG (last) is unchanged before renormalisation; after renormalisation it
    # keeps the same *relative* value, so the label stays NEGATIVE_OTHER.
    assert LABELS[int(out.argmax())] == "NEGATIVE_OTHER"


def test_batch_symmetrize_uses_the_label_axis():
    rng = np.random.default_rng(7)
    p = rng.random((11, len(LABELS)))
    q = rng.random((11, len(LABELS)))
    p /= p.sum(axis=1, keepdims=True)
    q /= q.sum(axis=1, keepdims=True)

    for mode in ("none", "reversible_only", "symmetric_neg"):
        batch = batch_symmetrize(p, q, mode)
        assert batch.shape == p.shape
        for row in range(len(p)):
            np.testing.assert_allclose(batch[row], symmetrize(p[row], q[row], mode))
        np.testing.assert_allclose(batch.sum(axis=1), np.ones(len(p)))


def test_symmetrize_single_vector_and_invalid_shapes():
    p = np.array([0.1, 0.2, 0.3, 0.4])
    q = np.array([0.4, 0.3, 0.2, 0.1])
    out = batch_symmetrize(p, q, "reversible_only")
    assert out.shape == (len(LABELS),)

    with pytest.raises(ValueError, match="same shape"):
        batch_symmetrize(p, q.reshape(1, len(LABELS)), "none")
    with pytest.raises(ValueError, match="1-D or 2-D"):
        batch_symmetrize(np.ones((2, 2, len(LABELS))), np.ones((2, 2, len(LABELS))), "none")
    with pytest.raises(ValueError, match="label axis"):
        batch_symmetrize(np.ones((2, 3)), np.ones((2, 3)), "none")


def test_cache_key_includes_model_identity():
    a = _cache_key("v1", "tfidf:model-a:loaded=1:enabled=1", "a", "b")
    b = _cache_key("v1", "tfidf:model-b:loaded=1:enabled=1", "a", "b")
    disabled = _cache_key("v1", "tfidf:model-a:loaded=1:enabled=0", "a", "b")
    assert a != b
    assert a != disabled


class BoomTier(Tier):
    name = "boom"
    model_id = "boom@1"

    def predict_proba(self, text1, text2):
        raise RuntimeError("simulated GPU OOM")


class FixedTier(Tier):
    name = "fixed"
    model_id = "fixed@1"

    def predict_proba(self, text1, text2):
        return np.tile(np.array([0.1, 0.2, 0.2, 0.5]), (len(text1), 1))


def test_ladder_falls_back_when_primary_raises():
    ladder = Ladder([BoomTier(), FixedTier()], breaker_threshold=1, breaker_cooldown_s=60)
    result = ladder.predict_proba(["a"], ["b"])
    assert result.tier == "fallback"
    assert result.model_id == "fixed@1"
    assert result.degraded is True


def test_ladder_does_not_promote_a_fallback_to_primary():
    # build_ladder() puts the fallback first when the primary artifact is
    # missing. It must still be reported as a fallback, not as "primary".
    ladder = Ladder([FixedTier()], primary_loaded=False)
    result = ladder.predict_proba(["a"], ["b"])
    assert result.tier == "fallback"
    assert result.degraded is True


def test_ladder_open_circuit_skips_tier():
    boom = BoomTier()
    ladder = Ladder([boom, FixedTier()], breaker_threshold=1, breaker_cooldown_s=60)
    ladder.predict_proba(["a"], ["b"])
    assert ladder.breakers["boom"].state == "open"
    # Second call must not even attempt the broken tier.
    result = ladder.predict_proba(["a"], ["b"])
    assert result.tier == "fallback"


def test_primary_can_be_disabled_at_runtime():
    ladder = Ladder([FixedTier()], breaker_threshold=1, breaker_cooldown_s=60)
    ladder.set_primary(False)
    with pytest.raises(Exception):
        ladder.predict_proba(["a"], ["b"])


def test_heuristic_preserves_containment_direction():
    tier = HeuristicTier()
    general = "a man is playing a guitar"
    specific = "a man is playing a guitar loudly"
    forward = tier.predict_proba([general], [specific])[0]
    backward = tier.predict_proba([specific], [general])[0]
    # The second phrase is more specific in the first call, so the first phrase
    # is the entailed one (BACKWARD); swapping flips it to FORWARD.
    assert LABELS[int(forward.argmax())] == "BACKWARD_ENTAILMENT"
    assert LABELS[int(backward.argmax())] == "FORWARD_ENTAILMENT"


def test_circuit_breaker_half_open_after_cooldown(monkeypatch):
    breaker = CircuitBreaker("t", threshold=1, cooldown_s=0.001)
    breaker.failure()
    assert breaker.state == "open"
    import time

    time.sleep(0.05)
    assert breaker.allow() is True  # half-open probe
    assert breaker.state == "half_open"
