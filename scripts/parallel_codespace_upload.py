"""Upload ZIP chunks concurrently, then append them in order on Codespaces."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import tempfile
import time

SPACE = "pairsense-ensemble-demo-695999wq6xxx25jg"
SOURCE = Path(r"C:\Users\PC\Downloads\ens_plus_rl_weights.zip")
REMOTE = "/home/codespace/ens_plus_rl_weights.zip"
CHUNK_SIZE = 24 * 1024 * 1024
WORKERS = 3


def run(args, capture=False):
    return subprocess.run(["gh", *args], check=True, text=True, capture_output=capture)


def main():
    total = SOURCE.stat().st_size
    query = f"if [ -f {REMOTE} ]; then stat -c %s {REMOTE}; else echo 0; fi"
    offset = int(run(["codespace", "ssh", "-c", SPACE, "--", query], capture=True).stdout.strip())
    print(f"Starting at {offset / 1024**2:.1f} / {total / 1024**2:.1f} MiB with {WORKERS} parallel uploads", flush=True)
    with tempfile.TemporaryDirectory() as directory:
        while offset < total:
            batch = []
            for start in range(offset, min(offset + CHUNK_SIZE * WORKERS, total), CHUNK_SIZE):
                end = min(start + CHUNK_SIZE, total)
                part = Path(directory) / f"weights-{start:012d}.part"
                with SOURCE.open("rb") as source:
                    source.seek(start)
                    part.write_bytes(source.read(end - start))
                batch.append((start, end, part))

            def upload(item):
                start, end, part = item
                target = f"remote:/home/codespace/{part.name}"
                for attempt in range(3):
                    try:
                        run(["codespace", "cp", "-c", SPACE, str(part), target])
                        return item
                    except subprocess.CalledProcessError:
                        if attempt == 2:
                            raise
                        print(f"Retrying chunk at {start / 1024**2:.1f} MiB", flush=True)
                        time.sleep(5)

            with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                uploaded = list(pool.map(upload, batch))
            uploaded.sort(key=lambda item: item[0])
            remote_parts = " ".join(f"/home/codespace/{item[2].name}" for item in uploaded)
            append = f"cat {remote_parts} >> {REMOTE} && rm -f {remote_parts}"
            run(["codespace", "ssh", "-c", SPACE, "--", append])
            offset = uploaded[-1][1]
            print(f"Uploaded {offset / 1024**2:.1f} / {total / 1024**2:.1f} MiB", flush=True)
    print("Weights ZIP upload completed.", flush=True)


if __name__ == "__main__":
    main()
