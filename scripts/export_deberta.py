"""Import the Colab DeBERTa checkpoint into the serving layout.

The results ZIP was produced with ``ZIP_INCLUDE_WEIGHTS=false``, so the trained
weights are not in this repository.  This script takes the folder that the
notebook saved to Google Drive and turns it into the directory the API expects:

    models/deberta_cons_l1.0/
        config.json
        model.safetensors | pytorch_model.bin
        tokenizer.json / tokenizer_config.json / special_tokens_map.json
        sentencepiece.bpe.model
        pairsense_metadata.json     <- label order + checksum + dev scores

Usage:
    python scripts/export_deberta.py \
        --src "G:/My Drive/.../full/runs/deberta_cons_l1.0/seed42/model" \
        --dst models/deberta_cons_l1.0

It validates the four-label head and rewrites ``id2label`` / ``label2id`` so a
checkpoint saved with a different label order cannot silently serve wrong
labels.  Set ``--check`` to also load the model with transformers and run one
pair end to end.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pairsense.labels import LABELS  # noqa: E402

WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "spiece.model",
    "sentencepiece.bpe.model",
    "vocab.txt",
)
CONFIG_FILES = ("config.json", "generation_config.json")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="Colab model directory")
    parser.add_argument("--dst", default=str(ROOT / "models" / "deberta_cons_l1.0"))
    parser.add_argument("--check", action="store_true", help="load the model and run one pair")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    if not src.exists():
        raise SystemExit(f"source not found: {src}")
    if dst.exists() and any(dst.iterdir()) and not args.overwrite:
        raise SystemExit(f"{dst} is not empty; pass --overwrite to replace it")

    weights = [src / name for name in WEIGHT_FILES if (src / name).exists()]
    if not weights:
        raise SystemExit(f"no weights in {src} (looked for {', '.join(WEIGHT_FILES)})")
    config_path = src / "config.json"
    if not config_path.exists():
        raise SystemExit(f"missing {config_path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    num_labels = int(config.get("num_labels", len(config.get("id2label", {})) or 0))
    if num_labels != len(LABELS):
        raise SystemExit(f"checkpoint has {num_labels} labels, expected {len(LABELS)} ({LABELS})")

    # Force the official label order, regardless of what the checkpoint stored.
    config["id2label"] = {str(i): label for i, label in enumerate(LABELS)}
    config["label2id"] = {label: i for i, label in enumerate(LABELS)}

    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, dst / "config.json")
    (dst / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    copied = ["config.json"]
    for candidate in weights:
        shutil.copy2(candidate, dst / candidate.name)
        copied.append(candidate.name)
    for name in TOKENIZER_FILES + CONFIG_FILES:
        candidate = src / name
        if candidate.exists() and candidate.name != "config.json":
            shutil.copy2(candidate, dst / name)
            copied.append(name)

    metadata = {
        "service": "pairsense-grounding-api",
        "task": "SemEval-2027 Task 2 DiCo-NLI (Track 1)",
        "source": str(src),
        "labels": list(LABELS),
        "weights": weights[0].name,
        "weights_sha256": sha256(dst / weights[0].name),
        "dev_metrics_reported": {
            "decoding": "reversible_only",
            "weighted_f1": 0.8219,
            "soft_cons": 0.9191,
            "hard_cons": 0.8534,
        },
        "note": (
            "Scores come from the team's 5-seed official dev report. Re-run "
            "scripts/evaluate_service.py after import to verify this artifact."
        ),
        "files": copied,
    }
    (dst / "pairsense_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"exported {len(copied)} files to {dst}")
    print(f"  weights : {weights[0].name} ({sha256(dst / weights[0].name)[:16]}...)")
    print(f"  labels  : {LABELS}")

    if args.check:
        print("loading with transformers ...")
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import torch

        tokenizer = AutoTokenizer.from_pretrained(str(dst))
        model = AutoModelForSequenceClassification.from_pretrained(str(dst)).eval()
        batch = tokenizer(
            ["a man is playing a guitar", "a man is playing an instrument"],
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt",
        )
        with torch.inference_mode():
            probs = torch.softmax(model(**batch).logits.float(), dim=-1)[0]
        best = int(probs.argmax())
        print(f"  smoke test: {LABELS[best]} ({float(probs[best]):.3f})")
        if LABELS[best] != "EQUIVALENCE":
            print("  warning: expected EQUIVALENCE for this pair; check the checkpoint")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
