"""End-to-end demo against a running PairSense instance.

Usage:
    python scripts/demo.py --base-url http://127.0.0.1:8000 --admin-token demo-admin
    python scripts/demo.py --base-url https://api.example.com \
        --admin-token "$ADMIN_TOKEN" --api-key "$API_KEY"

It exercises the public surface, the reversal decoder and the kill switch, and
prints the tier mix at the end. Windows/Linux wrappers: scripts/demo.ps1 and
scripts/demo.sh.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request


def call(base: str, path: str, payload: dict | None = None, headers: dict | None = None,
         method: str | None = None) -> tuple[int, dict | str]:
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        base.rstrip("/") + path,
        data=data,
        method=method or ("POST" if data is not None else "GET"),
        headers={"content-type": "application/json", **(headers or {})},
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            body = response.read().decode()
            try:
                return response.status, json.loads(body)
            except json.JSONDecodeError:
                return response.status, body
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()
    except urllib.error.URLError as error:
        return 0, f"connection failed: {error.reason}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--admin-token", default=os.getenv("ADMIN_TOKEN", "demo-admin"))
    parser.add_argument("--api-key", default=os.getenv("API_KEY", ""))
    parser.add_argument("--metrics-token", default=os.getenv("METRICS_TOKEN", ""))
    args = parser.parse_args()
    base = args.base_url
    admin = {"X-Admin-Token": args.admin_token}
    api = {"X-API-Key": args.api_key} if args.api_key else {}
    metrics_headers = {"X-Metrics-Token": args.metrics_token} if args.metrics_token else {}

    status, health = call(base, "/healthz")
    print(f"[health] {status} {json.dumps(health)}")
    if status != 200:
        return 1

    pair = {"text1": "A man is playing a guitar.", "text2": "A man is playing an instrument."}
    status, body = call(base, "/v1/nli", pair, api)
    if status != 200 or not isinstance(body, dict):
        print(f"[nli] {status} {body}")
        return 1
    print(f"[nli] {status} {body['label']} conf={body['confidence']:.3f} "
          f"tier={body['model_tier']} {body['latency_ms']:.1f} ms")

    status, body = call(base, "/v1/pairs", pair, api)
    if status != 200 or not isinstance(body, dict):
        print(f"[pairs] {status} {body}")
        return 1
    print(f"[pairs] {status} {body['forward']['label']} <-> {body['reverse']['label']} "
          f"consistent={body['consistent']} decoding={body['decoding']}")

    batch = {"pairs": [
        pair,
        {"text1": "A dog is barking.", "text2": "The weather is sunny."},
        {"text1": "She bought a red car.", "text2": "She bought a vehicle."},
    ]}
    status, body = call(base, "/v1/nli:batch", batch, api)
    if status != 200 or not isinstance(body, dict):
        print(f"[batch] {status} {body}")
        return 1
    print(f"[batch] {status} labels={[row['label'] for row in body['results']]}")

    print("[kill switch] disabling primary ...")
    status, body = call(base, "/admin/model", {"primary_enabled": False}, admin)
    if status != 200 or not isinstance(body, dict):
        print(f"  admin -> {status} {body}")
        return 1
    print(f"  admin -> {status} primary_enabled={body['primary_enabled']}")
    status, body = call(base, "/v1/nli", pair, api)
    if status != 200 or not isinstance(body, dict):
        print(f"  /v1/nli -> {status} {body}")
        return 1
    print(f"  /v1/nli -> {body['label']} tier={body['model_tier']} degraded={body['degraded']}")
    status, body = call(base, "/admin/model", {"primary_enabled": True}, admin)
    if status != 200 or not isinstance(body, dict):
        print(f"  restored -> {status} {body}")
        return 1
    print(f"  restored -> {status} primary_enabled={body['primary_enabled']}")

    status, metrics = call(base, "/metrics", headers=metrics_headers)
    if status == 200 and isinstance(metrics, str):
        tier_lines = [line for line in metrics.splitlines() if line.startswith("pairsense_model_tier_total")]
        print("[metrics] " + " | ".join(tier_lines))
    elif status == 404:
        print("[metrics] not exposed publicly (expected)")
    else:
        print(f"[metrics] {status} (set --metrics-token if the endpoint is protected)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
