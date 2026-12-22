"""Resume a large Codespaces upload in retryable small pieces."""
from pathlib import Path
import subprocess
import tempfile
import time

SPACE = "pairsense-ensemble-demo-695999wq6xxx25jg"
SOURCE = Path(r"C:\Users\PC\Downloads\ens_plus_rl_weights.zip")
REMOTE = "/home/codespace/ens_plus_rl_weights.zip"
CHUNK_SIZE = 24 * 1024 * 1024


def run(args, capture=False):
    return subprocess.run(["gh", *args], check=True, text=True, capture_output=capture)


def main():
    total = SOURCE.stat().st_size
    query = f"if [ -f {REMOTE} ]; then stat -c %s {REMOTE}; else echo 0; fi"
    offset = int(run(["codespace", "ssh", "-c", SPACE, "--", query], capture=True).stdout.strip())
    print(f"Continuing at {offset / 1024**2:.1f} / {total / 1024**2:.1f} MiB", flush=True)
    with tempfile.TemporaryDirectory() as directory:
        part = Path(directory) / "weights.part"
        while offset < total:
            end = min(offset + CHUNK_SIZE, total)
            with SOURCE.open("rb") as source:
                source.seek(offset)
                part.write_bytes(source.read(end - offset))
            try:
                run(["codespace", "cp", "-c", SPACE, str(part), "remote:/home/codespace/weights.part"])
                append = f"cat /home/codespace/weights.part >> {REMOTE} && rm /home/codespace/weights.part"
                run(["codespace", "ssh", "-c", SPACE, "--", append])
                offset = end
                print(f"Uploaded {offset / 1024**2:.1f} / {total / 1024**2:.1f} MiB", flush=True)
            except subprocess.CalledProcessError:
                print("Connection interrupted. Run this helper again to resume from the remote file size.", flush=True)
                raise
    print("Weights ZIP upload completed.", flush=True)


if __name__ == "__main__":
    main()
