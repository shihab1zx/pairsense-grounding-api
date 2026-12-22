"""Upload the prepared demo to the selected Codespace and start deployment."""
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "tmp" / "pairsense-ensemble.zip"
WEIGHTS = Path(r"C:\Users\PC\Downloads\ens_plus_rl_weights.zip")


def main():
    gh = shutil.which("gh")
    if not gh or not BUNDLE.is_file() or not WEIGHTS.is_file():
        raise RuntimeError("GitHub CLI, application bundle, or weights are missing.")
    spaces = json.loads(subprocess.check_output([
        gh, "codespace", "list", "--repo", "shihab1zx/pairsense-grounding-api",
        "--json", "name,displayName,state",
    ], text=True))
    if not spaces:
        raise RuntimeError("No Codespace found for this repository.")
    if len(spaces) == 1:
        name = spaces[0]["name"]
    else:
        for space in spaces:
            print(space, flush=True)
        name = input("Enter the exact Codespace name: ").strip()
        if name not in {space["name"] for space in spaces}:
            raise RuntimeError("Codespace not found in the list.")
    print(f"Uploading to {name}", flush=True)
    for source, destination in (
        (BUNDLE, "remote:/home/codespace/pairsense-ensemble.zip"),
        (WEIGHTS, "remote:/home/codespace/ens_plus_rl_weights.zip"),
    ):
        subprocess.run([gh, "codespace", "cp", "-c", name, str(source), destination], check=True)
    command = (
        "python3 -m zipfile -e /home/codespace/pairsense-ensemble.zip "
        "/home/codespace/pairsense-ensemble && "
        "bash /home/codespace/pairsense-ensemble/deploy/codespaces/deploy_ensemble.sh"
    )
    subprocess.run([gh, "codespace", "ssh", "-c", name, "--", command], check=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Deployment failed: {exc}", flush=True)
