#!/usr/bin/env python3
"""Reconstruct training words seen by LoRA iteration 200.

Mirrors mlx_lm length-sorted fixed batches with batch-order shuffle
(seed from configs/lora_main.yaml). Writes:
  phase1a/processed/train_words_seen_by_it200.txt
  phase1a/processed/train_words_seen_by_it200_meta.json

Requires local HF model cache (HF_HUB_OFFLINE=1 recommended).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from mlx_lm.lora import CONFIG_DEFAULTS
from mlx_lm.tuner.datasets import load_dataset
from mlx_lm.utils import load

import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from common import load_experiment_config, resolve_model_path  # noqa: E402


def main() -> None:
    cfg = load_experiment_config(str(ROOT / "configs/experiment.yaml"))
    lcfg = yaml.safe_load((ROOT / "configs/lora_main.yaml").read_text())
    args = {**CONFIG_DEFAULTS}
    args.update({k: v for k, v in lcfg.items() if k != "run_kind"})
    args["model"] = str(resolve_model_path(cfg["model"]["repo_id"], cfg["model"]["revision"]))
    args["train"] = True
    ns = SimpleNamespace(**args)

    _, tokenizer = load(ns.model)
    train_set, _, _ = load_dataset(ns, tokenizer)

    lengths = [len(train_set.process(train_set[i])[0]) for i in range(len(train_set))]
    idx = sorted(range(len(train_set)), key=lambda i: lengths[i])
    batch_size = int(lcfg["batch_size"])
    n_batches = len(idx) // batch_size
    batch_groups = [idx[i * batch_size : (i + 1) * batch_size] for i in range(n_batches)]
    order = np.random.default_rng(lcfg["seed"]).permutation(n_batches)
    iters_selected = 200
    seen_idx = [j for b in order[:iters_selected] for j in batch_groups[b]]

    words = []
    with open(ROOT / "data/processed/lora/main/train.jsonl", encoding="utf-8") as f:
        for line in f:
            msg = json.loads(line)["messages"][0]["content"]
            parts = msg.split("\n")
            wi = parts.index("Word")
            w = parts[wi + 2] if parts[wi + 1] == "" else parts[wi + 1]
            words.append(w)
    assert len(words) == 2000
    seen_words = [words[i] for i in seen_idx]

    out_dir = ROOT / "phase1a/processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_words_seen_by_it200.txt").write_text("\n".join(seen_words) + "\n")
    meta = {
        "n_seen": len(seen_words),
        "iters": iters_selected,
        "batch_size": batch_size,
        "seed": lcfg["seed"],
        "method": "length-sorted fixed batches; batch order shuffled with "
        "np.random.default_rng(seed).permutation; first 200 batches",
        "token_length_min_max": [min(lengths), max(lengths)],
    }
    (out_dir / "train_words_seen_by_it200_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {len(seen_words)} words")


if __name__ == "__main__":
    main()
