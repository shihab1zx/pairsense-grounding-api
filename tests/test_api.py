"""API-level tests for the PairSense service.

These exercise the real app factory (lifespan included) with the lightweight
TF-IDF artifact, so they cover model loading, batching, caching, the fallback
ladder and the admin kill switch together.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pairsense.app import create_app
from pairsense.config import Settings
from pairsense.labels import LABELS, REVERSIBLE_LABELS, reverse_label

ROOT = Path(__file__).resolve().parents[1]
ADMIN = {"X-Admin-Token": "test-admin"}


def make_settings(**overrides) -> Settings:
    base = dict(
        root=ROOT,
        model_version="test-version",
        primary_kind="tfidf",
        primary_path=Path("models/tfidf_directional.joblib"),
        fallback_kind="heuristic",
        heuristic_enabled=True,
        cache_enabled=False,
        rate_limit_per_min=0,
        admin_token="test-admin",
        decoding="reversible_only",
        max_batch_items=8,
        log_level="ERROR",
        access_log=False,
        enable_docs=False,
    )
    base.update(overrides)
    return Settings(**base)


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(make_settings())) as test_client:
        yield test_client


def test_health_and_version(client):
    health = client.get("/healthz").json()
    assert health["status"] == "ok"
    assert health["primary_loaded"] is True
    assert health["labels"] == list(LABELS)

    version = client.get("/version").json()
    assert version["service_version"]
    assert [tier["name"] for tier in version["tiers"]] == ["tfidf", "heuristic"]
    assert version["decoding"] == "reversible_only"
    assert version["cache_backend"] == "none"


def test_single_prediction_shape(client):
    response = client.post(
        "/v1/nli",
        json={"text1": "A man is playing a guitar.", "text2": "A man is playing an instrument."},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in LABELS
    assert body["model_tier"] == "primary"
    assert body["degraded"] is False
    assert body["cached"] is False
    assert abs(sum(body["probs"].values()) - 1.0) < 1e-6
    assert body["request_id"]
    assert response.headers["X-Request-ID"] == body["request_id"]


def test_pairs_respect_reversal_algebra(client):
    response = client.post(
        "/v1/pairs",
        json={"text1": "A man is playing a guitar.", "text2": "A man is playing an instrument."},
    )
    assert response.status_code == 200
    body = response.json()
    forward = body["forward"]["label"]
    reverse = body["reverse"]["label"]
    if forward in REVERSIBLE_LABELS:
        assert reverse == reverse_label(forward)
        assert body["consistent"] is True
    else:
        assert reverse == "NEGATIVE_OTHER"


def test_batch_rows_match_single_rows(client):
    pairs = [
        {"text1": "The cat sat on the mat.", "text2": "A cat is on a mat."},
        {"text1": "A dog barks.", "text2": "The weather is sunny."},
        {"text1": "She bought a red car.", "text2": "She bought a vehicle."},
    ]
    batch = client.post("/v1/nli:batch", json={"pairs": pairs})
    assert batch.status_code == 200
    results = batch.json()["results"]
    assert len(results) == len(pairs)
    for pair, result in zip(pairs, results):
        single = client.post("/v1/nli", json=pair).json()
        # Batching must not mix rows: the class distribution has to match.
        assert result["label"] == single["label"]
        assert result["probs"].keys() == single["probs"].keys()


def test_cache_can_be_disabled(client):
    payload = {"text1": "A bird flies.", "text2": "A bird can fly."}
    first = client.post("/v1/nli", json=payload).json()
    second = client.post("/v1/nli", json=payload).json()
    assert first["cached"] is False
    assert second["cached"] is False


def test_admin_kill_switch_falls_back_and_recovers(client):
    disabled = client.post("/admin/model", json={"primary_enabled": False}, headers=ADMIN)
    assert disabled.status_code == 200
    assert disabled.json()["primary_enabled"] is False

    degraded = client.post(
        "/v1/nli", json={"text1": "A man is playing a guitar.", "text2": "A man is playing an instrument."}
    ).json()
    assert degraded["model_tier"] == "heuristic"
    assert degraded["degraded"] is True
    assert client.get("/readyz").json()["status"] == "degraded"

    enabled = client.post("/admin/model", json={"primary_enabled": True}, headers=ADMIN)
    assert enabled.status_code == 200
    recovered = client.post(
        "/v1/nli", json={"text1": "A man is playing a guitar.", "text2": "A man is playing an instrument."}
    ).json()
    assert recovered["model_tier"] == "primary"


def test_admin_requires_token(client):
    assert client.post("/admin/model", json={"primary_enabled": False}).status_code == 403
    assert client.post(
        "/admin/model", json={"primary_enabled": False}, headers={"X-Admin-Token": "wrong"}
    ).status_code == 403


def test_validation_rejects_empty_and_oversized(client):
    assert client.post("/v1/nli", json={"text1": "", "text2": "x"}).status_code == 422
    # Schema accepts at most 64 pairs; the configured service limit is 8 here.
    too_many = {"pairs": [{"text1": "a", "text2": "b"}] * 9}
    assert client.post("/v1/nli:batch", json=too_many).status_code == 413
    schema_limit = {"pairs": [{"text1": "a", "text2": "b"}] * 65}
    assert client.post("/v1/nli:batch", json=schema_limit).status_code == 422


def test_metrics_endpoint(client):
    body = client.get("/metrics").text
    assert "pairsense_requests_total" in body
    assert "pairsense_model_tier_total" in body
    assert "pairsense_circuit_open" in body
    assert "pairsense_primary_loaded" in body


@pytest.fixture()
def missing_primary_client():
    settings = make_settings(primary_path=Path("models/does_not_exist.joblib"))
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def test_missing_primary_is_reported_as_degraded(missing_primary_client):
    health = missing_primary_client.get("/healthz").json()
    assert health["status"] == "degraded"
    assert health["primary_loaded"] is False
    assert health["primary_enabled"] is True

    ready = missing_primary_client.get("/readyz")
    assert ready.status_code == 200
    assert ready.headers["X-Model-Degraded"] == "1"
    assert ready.json()["status"] == "degraded"
    assert ready.json()["tiers"] == ["heuristic"]

    version = missing_primary_client.get("/version").json()
    assert version["primary_loaded"] is False
    assert version["primary_error"]

    body = missing_primary_client.post(
        "/v1/nli",
        json={"text1": "A man is playing a guitar.", "text2": "A man is playing an instrument."},
    ).json()
    assert body["model_tier"] == "heuristic"
    assert body["degraded"] is True
    assert "pairsense_primary_loaded 0.0" in missing_primary_client.get("/metrics").text


def test_warm_cache_cannot_bypass_kill_switch():
    settings = make_settings(cache_enabled=True, redis_url="")
    payload = {"text1": "A bird flies.", "text2": "A bird can fly."}
    with TestClient(create_app(settings)) as cached_client:
        first = cached_client.post("/v1/nli", json=payload).json()
        assert first["model_tier"] == "primary"
        assert first["cached"] is False

        warm = cached_client.post("/v1/nli", json=payload).json()
        assert warm["model_tier"] == "primary"
        assert warm["cached"] is True

        toggle = cached_client.post(
            "/admin/model", json={"primary_enabled": False}, headers=ADMIN
        )
        assert toggle.status_code == 200

        after = cached_client.post("/v1/nli", json=payload).json()
        assert after["model_tier"] == "heuristic"
        assert after["cached"] is False
        assert after["degraded"] is True
