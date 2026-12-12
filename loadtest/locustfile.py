"""Locust load profile for the PairSense Grounding API.

Traffic mix modelled on an AI-observability customer:
  60%  single claim check          POST /v1/nli
  20%  bidirectional check         POST /v1/pairs
  15%  batch of 8 claim atoms      POST /v1/nli:batch
   5%  readiness probe             GET  /readyz

Run:
  locust -f loadtest/locustfile.py --headless -u 50 -r 5 -t 45s --host http://127.0.0.1:8000
Pass EXPECT_FALLBACK=1 during the failure test to assert that no request is
served by the primary tier.
"""

from __future__ import annotations

import csv
import json
import os
import random
from pathlib import Path

from locust import HttpUser, between, task

ROOT = Path(__file__).resolve().parents[1]
DEV_CSV = Path(os.getenv("DICO_DEV_CSV", ROOT / "data" / "dev_track1.csv"))
API_KEY = os.getenv("API_KEY", "")
EXPECT_FALLBACK = os.getenv("EXPECT_FALLBACK", "0") == "1"
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "15"))


def load_pairs() -> list[tuple[str, str]]:
    with DEV_CSV.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    pairs = [(row["text1"], row["text2"]) for row in rows]
    if not pairs:
        raise RuntimeError(f"no pairs in {DEV_CSV}")
    return pairs


PAIRS = load_pairs()
HEADERS = {"Content-Type": "application/json"}
if API_KEY:
    HEADERS["X-API-Key"] = API_KEY


class GroundingUser(HttpUser):
    wait_time = between(0.2, 0.6)

    def on_start(self) -> None:
        self.headers = dict(HEADERS)

    @staticmethod
    def _tiers(payload: dict) -> list[str]:
        """Return every tier in a single, pairs or batch response."""
        results = payload.get("results")
        if isinstance(results, list):
            return [row.get("model_tier") for row in results if isinstance(row, dict)]
        return [payload.get("model_tier")]

    def _error(self, response, name: str) -> str | None:
        if response.status_code != 200:
            return f"{name}: HTTP {response.status_code} {response.text[:200]}"
        try:
            payload = response.json()
        except json.JSONDecodeError:
            return f"{name}: non-JSON response"
        if EXPECT_FALLBACK:
            tiers = self._tiers(payload)
            if not tiers:
                return f"{name}: response has no model tier"
            if any(tier not in {"fallback", "heuristic"} for tier in tiers):
                return f"{name}: non-fallback tier {tiers} served a request during the failure test"
        return None

    def _check(self, response, name: str) -> None:
        error = self._error(response, name)
        if error:
            response.failure(error)
        else:
            response.success()

    @task(60)
    def single(self) -> None:
        text1, text2 = random.choice(PAIRS)
        with self.client.post(
            "/v1/nli",
            json={"text1": text1, "text2": text2},
            headers=self.headers,
            timeout=REQUEST_TIMEOUT,
            catch_response=True,
            name="POST /v1/nli",
        ) as response:
            self._check(response, "single")

    @task(20)
    def paired(self) -> None:
        text1, text2 = random.choice(PAIRS)
        with self.client.post(
            "/v1/pairs",
            json={"text1": text1, "text2": text2},
            headers=self.headers,
            timeout=REQUEST_TIMEOUT,
            catch_response=True,
            name="POST /v1/pairs",
        ) as response:
            error = self._error(response, "pairs")
            if error:
                response.failure(error)
                return
            body = response.json()
            # NEGATIVE_OTHER has no official reverse: a NEG/NEG pair is not
            # an inconsistency, it is simply outside SoftCons.
            forward = body.get("forward", {}).get("label")
            reverse = body.get("reverse", {}).get("label")
            expected = {
                "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
                "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
                "EQUIVALENCE": "EQUIVALENCE",
            }.get(forward)
            if expected is not None and reverse != expected:
                response.failure(f"inconsistent pair: {forward} -> {reverse}")
            else:
                response.success()

    @task(15)
    def batch(self) -> None:
        chosen = random.sample(PAIRS, k=8)
        payload = {"pairs": [{"text1": a, "text2": b} for a, b in chosen]}
        with self.client.post(
            "/v1/nli:batch",
            json=payload,
            headers=self.headers,
            timeout=REQUEST_TIMEOUT,
            catch_response=True,
            name="POST /v1/nli:batch",
        ) as response:
            self._check(response, "batch")

    @task(5)
    def ready(self) -> None:
        with self.client.get(
            "/readyz",
            timeout=REQUEST_TIMEOUT,
            catch_response=True,
            name="GET /readyz",
        ) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"HTTP {response.status_code}")
