"""Local inference for the five members of the seed-42 ens_plus_rl bundle."""

from __future__ import annotations

import gc
import json
import logging
import os
from pathlib import Path
from typing import Sequence

import numpy as np

from .labels import ID2LABEL, LABEL2ID, LABELS
from .models import Tier

logger = logging.getLogger(__name__)


class EnsembleTier(Tier):
    """Average the five trained members. Encoders are loaded one at a time."""

    name = "ensemble"
    model_id = "ens-plus-rl-seed42"

    def __init__(self, path: Path, *, device: str = "cpu", batch_size: int = 2):
        import torch

        self.root = path
        self._torch = torch
        self.device = torch.device("cpu" if device == "auto" else device)
        self.batch_size = max(1, batch_size)
        torch.set_num_threads(max(1, int(os.getenv("TORCH_NUM_THREADS", "4"))))
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        expected = ["nli_base_cls4", "nli_base_dir", "llm_lora", "rl_cls4", "rl_dir"]
        if [m["name"] for m in manifest["members"]] != expected:
            raise ValueError("The ensemble manifest does not contain the expected five members")
        if manifest["labels"] != list(LABELS):
            raise ValueError("The ensemble label order does not match PairSense")
        self.paths = {
            name: path / "final_fit" / "runs" / f"deberta_{name}" / "seed42" / "model"
            for name in expected
        }
        for name, folder in self.paths.items():
            weight = "adapter_model.safetensors" if name == "llm_lora" else "model.safetensors"
            if not (folder / weight).is_file():
                raise FileNotFoundError(folder / weight)
        self.qwen_base = path / "qwen_base"
        if not (self.qwen_base / "config.json").is_file() or not list(self.qwen_base.glob("model*.safetensors")):
            raise FileNotFoundError(f"Qwen base weights are missing from {self.qwen_base}")
        self._qwen = None

    def _encoder(self, name: str, text1: list[str], text2: list[str]) -> np.ndarray:
        import torch.nn.functional as F
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch = self._torch
        folder = self.paths[name]
        spec = json.loads((folder.parent / "config.json").read_text(encoding="utf-8"))
        tok = AutoTokenizer.from_pretrained(str(folder), use_fast=False, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            str(folder), torch_dtype=torch.float32, low_cpu_mem_usage=True, local_files_only=True
        ).to(self.device).eval()
        try:
            parts = []
            with torch.inference_mode():
                for start in range(0, len(text1), self.batch_size):
                    a, b = text1[start:start + self.batch_size], text2[start:start + self.batch_size]
                    directional = spec["head"] == "nli_dir"
                    if directional:
                        a, b = a + b, b + a
                    inputs = tok(a, b, padding=True, truncation=True, max_length=64, return_tensors="pt").to(self.device)
                    logits = model(**inputs).logits.float()
                    if directional:
                        ent = int(spec["ent_index"])
                        other = [i for i in range(logits.shape[-1]) if i != ent]
                        margins = logits[:, ent] - torch.logsumexp(logits[:, other], dim=-1)
                        forward, backward = torch.sigmoid(margins).chunk(2)
                        probs = torch.stack((forward * backward, forward * (1 - backward),
                                             (1 - forward) * backward, (1 - forward) * (1 - backward)), dim=-1)
                    else:
                        order = [int(model.config.label2id[label]) for label in LABELS]
                        probs = torch.softmax(logits, dim=-1)[:, order]
                    parts.append(probs.cpu().numpy())
            return np.concatenate(parts, axis=0)
        finally:
            del model, tok
            gc.collect()

    def _load_qwen(self):
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch = self._torch
        folder = self.paths["llm_lora"]
        tok = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"
        # Half precision keeps the base model manageable on the local CPU.
        dtype = torch.float16 if self.device.type == "cpu" else torch.float16
        base = AutoModelForSequenceClassification.from_pretrained(
            str(self.qwen_base), num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID,
            torch_dtype=dtype, low_cpu_mem_usage=True, local_files_only=True,
        ).to(self.device)
        base.config.pad_token_id = tok.pad_token_id
        model = PeftModel.from_pretrained(base, str(folder), local_files_only=True).eval()
        return tok, model

    def _qwen_probs(self, text1: list[str], text2: list[str]) -> np.ndarray:
        torch = self._torch
        if self._qwen is None:
            logger.info("Loading local Qwen base and LoRA adapter")
            self._qwen = self._load_qwen()
        tok, model = self._qwen
        parts = []
        with torch.inference_mode():
            for start in range(0, len(text1), self.batch_size):
                pairs = zip(text1[start:start + self.batch_size], text2[start:start + self.batch_size])
                prompts = [f"Phrase A: {a}\nPhrase B: {b}\nRelation between A and B (equivalent, A entails B, B entails A, or other):" for a, b in pairs]
                inputs = tok(prompts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(self.device)
                parts.append(torch.softmax(model(**inputs).logits.float(), dim=-1).cpu().numpy())
        return np.concatenate(parts, axis=0)

    def predict_proba(self, text1: Sequence[str], text2: Sequence[str]) -> np.ndarray:
        a, b = list(text1), list(text2)
        if not a:
            return np.empty((0, len(LABELS)), dtype=float)
        predictions = []
        for name in ("nli_base_cls4", "nli_base_dir", "rl_cls4", "rl_dir"):
            logger.info("Running ensemble member %s", name)
            predictions.append(self._encoder(name, a, b))
        logger.info("Running ensemble member llm_lora")
        predictions.append(self._qwen_probs(a, b))
        return np.mean(predictions, axis=0)

    def close(self) -> None:
        self._qwen = None
        gc.collect()
