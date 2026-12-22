"""Resume the official Qwen checkpoint download and verify its SHA-256."""

import hashlib
from pathlib import Path
import time

import requests

ROOT = Path(__file__).resolve().parents[1] / "models" / "ens_plus_rl" / "qwen_base"
URL = "https://huggingface.co/Qwen/Qwen2.5-1.5B/resolve/main/model.safetensors"
SIZE = 3087467144
SHA256 = "a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796"
TARGET = ROOT / "model.safetensors"
PART = ROOT / "model.safetensors.prefix"


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    if TARGET.exists() and TARGET.stat().st_size == SIZE:
        print(f"Checkpoint already present at {TARGET}")
        return
    for attempt in range(1, 11):
        offset = PART.stat().st_size if PART.exists() else 0
        try:
            if offset < SIZE:
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                with requests.get(URL, headers=headers, stream=True, timeout=(30, 120)) as response:
                    response.raise_for_status()
                    resumed = offset > 0 and response.status_code == 206
                    if resumed and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError("Unexpected download range")
                    total = offset if resumed else 0
                    report = total + 32 * 1024**2
                    with PART.open("ab" if resumed else "wb") as output:
                        for data in response.iter_content(1024**2):
                            if not data:
                                continue
                            output.write(data)
                            total += len(data)
                            if total >= report:
                                output.flush()
                                print(f"Downloaded {total / 1024**2:.0f}/{SIZE / 1024**2:.0f} MiB", flush=True)
                                report = total + 32 * 1024**2
                if total != SIZE:
                    raise ValueError("Incomplete download")
            digest = hashlib.sha256()
            with PART.open("rb") as source:
                while data := source.read(8 * 1024**2):
                    digest.update(data)
            if digest.hexdigest() != SHA256:
                raise ValueError("Checkpoint checksum mismatch")
            PART.replace(TARGET)
            print(f"Verified checkpoint saved to {TARGET}", flush=True)
            return
        except (requests.RequestException, OSError, ValueError) as exc:
            print(f"Attempt {attempt} interrupted ({type(exc).__name__}); retrying.", flush=True)
            if attempt < 10:
                time.sleep(min(attempt * 3, 30))
    raise RuntimeError("Unable to complete the Qwen checkpoint download")


if __name__ == "__main__":
    main()
