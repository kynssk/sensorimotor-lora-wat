"""LoRA training via MLX-LM's own training code, with logging and provenance.

Usage:
  python scripts/train_lora.py --lora-config configs/lora_smoke.yaml
  python scripts/train_lora.py --lora-config configs/lora_main.yaml

This reproduces mlx_lm.lora.run() (seed, load, load_dataset, train_model) but
  * loads the base model from the pinned revision in configs/experiment.yaml (local cache only),
  * always starts from fresh LoRA weights (resume_adapter_file is refused) in a new adapter directory,
  * records config, pre-training checks, losses, speed, peak memory and timing in the adapter directory.
The base model weights are never written.
"""

import argparse
import contextlib
import json
import math
import sys
import time
import types
from pathlib import Path

import mlx.core as mx
import numpy as np
import yaml
from mlx_lm.lora import CONFIG_DEFAULTS, train_model
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.datasets import load_dataset
from mlx_lm.utils import load

from common import (ROOT, git_commit, load_experiment_config, now_utc, prompt_tokens, rel, resolve_model_path,
                    sha256_file)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()

    def isatty(self):
        return False


class JSONLCallback(TrainingCallback):
    def __init__(self, path, t0):
        self.path, self.t0 = path, t0

    def _write(self, kind, info):
        rec = {"kind": kind, "elapsed_s": time.perf_counter() - self.t0, **info}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def on_train_loss_report(self, info):
        self._write("train", info)

    def on_val_loss_report(self, info):
        self._write("val", info)


def batch_coverage(dataset, batch_size, iters, max_seq_length):
    """Mirror mlx_lm.tuner.trainer.iterate_batches to report how often each example is used."""
    lengths = [len(dataset.process(dataset[i])[0]) for i in range(len(dataset))]
    idx = sorted(range(len(dataset)), key=lambda i: lengths[i])
    n_batches = len(idx) // batch_size
    dropped = idx[n_batches * batch_size:]
    full_passes, rest = divmod(iters, n_batches)
    return {
        "n_examples": len(dataset),
        "n_batches_per_pass": n_batches,
        "examples_never_batched": len(dropped),
        "iters": iters,
        "full_passes_over_batches": full_passes,
        "extra_batches_in_partial_pass": rest,
        "each_example_used_exactly_once": full_passes == 1 and rest == 0 and not dropped,
        "token_length_min_max": [min(lengths), max(lengths)],
        "n_longer_than_max_seq_length": sum(l > max_seq_length for l in lengths),
        "note": "Batches are fixed groups of length-sorted examples; only the order of batches is shuffled "
                "(np.random.permutation, seeded by `seed`).",
    }


def mask_check(dataset, tokenizer):
    d = dataset[0]
    tokens, offset = dataset.process(d)
    inference_prefix = prompt_tokens(tokenizer, d["messages"][:-1])
    return {
        "mask_prompt_offset": offset,
        "total_tokens": len(tokens),
        "n_loss_tokens": len(tokens) - offset,
        "prompt_prefix_equals_inference_prompt": list(tokens[:offset]) == list(inference_prefix),
        "first_loss_token_text": tokenizer.decode(tokens[offset:offset + 3]),
        "trained_segment_text": tokenizer.decode(tokens[offset:]),
        "last_masked_text": tokenizer.decode(tokens[max(0, offset - 6):offset]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--lora-config", required=True)
    a = ap.parse_args()

    cfg = load_experiment_config(a.config)
    lcfg = yaml.safe_load((ROOT / a.lora_config).read_text())
    run_kind = lcfg.pop("run_kind")
    adapter_dir = ROOT / lcfg["adapter_path"]
    if not str(Path(lcfg["adapter_path"])).startswith(f"adapters/{run_kind}/"):
        raise SystemExit(f"adapter_path must be under adapters/{run_kind}/")
    if lcfg.get("resume_adapter_file"):
        raise SystemExit("resume_adapter_file is not allowed: every run starts from the untrained base model.")
    if adapter_dir.exists() and any(adapter_dir.iterdir()):
        raise SystemExit(f"{rel(adapter_dir)} already exists; choose a new adapter_path.")
    adapter_dir.mkdir(parents=True)

    model_path = resolve_model_path(cfg["model"]["repo_id"], cfg["model"]["revision"])
    args = dict(CONFIG_DEFAULTS)
    args.update(lcfg)
    args.update({"model": model_path, "train": True, "test": False, "resume_adapter_file": None,
                 "data": str(ROOT / lcfg["data"]), "adapter_path": str(adapter_dir), "report_to": None})
    args = types.SimpleNamespace(**args)

    log_f = open(adapter_dir / "train.log", "w")
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(Tee(sys.__stdout__, log_f)), contextlib.redirect_stderr(Tee(sys.__stderr__, log_f)):
        print(f"[{now_utc()}] run_kind={run_kind} config={a.lora_config} model={cfg['model']}")
        np.random.seed(args.seed)
        mx.reset_peak_memory()
        model, tokenizer = load(model_path)
        train_set, valid_set, _ = load_dataset(args, tokenizer)

        checks = {
            "train": batch_coverage(train_set, args.batch_size, args.iters, args.max_seq_length),
            "valid_n_examples": len(valid_set),
            "valid_batches_evaluated": len(valid_set) // args.batch_size if args.val_batches == -1
            else min(len(valid_set) // args.batch_size, args.val_batches),
            "mask": mask_check(train_set, tokenizer),
        }
        (adapter_dir / "pretrain_checks.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False))
        print(json.dumps(checks, indent=2, ensure_ascii=False))
        if not checks["mask"]["prompt_prefix_equals_inference_prompt"]:
            raise SystemExit("Training prompt prefix differs from the inference prompt.")

        meta = {
            "run_kind": run_kind, "started_at_utc": now_utc(), "lora_config_file": a.lora_config,
            "lora_config": lcfg, "resolved_args": {k: v for k, v in vars(args).items()},
            "model": cfg["model"], "model_path": model_path,
            "data_files": {p.name: sha256_file(p) for p in sorted((ROOT / lcfg["data"]).glob("*.jsonl"))},
            "git": git_commit(),
        }
        (adapter_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

        t_train = time.perf_counter()
        train_model(args, model, train_set, valid_set, JSONLCallback(adapter_dir / "metrics.jsonl", t_train))
        train_seconds = time.perf_counter() - t_train

        metrics = [json.loads(l) for l in open(adapter_dir / "metrics.jsonl")]
        tr = [m for m in metrics if m["kind"] == "train"]
        va = [m for m in metrics if m["kind"] == "val"]
        summary = {
            "finished_at_utc": now_utc(),
            "train_seconds": train_seconds,
            "total_seconds_incl_loading": time.perf_counter() - t0,
            "val_seconds_total": sum(m["val_time"] for m in va),
            "peak_memory_gb": mx.get_peak_memory() / 1e9,
            "final_train_loss": tr[-1]["train_loss"] if tr else None,
            "val_losses": {m["iteration"]: m["val_loss"] for m in va},
            "all_losses_finite": all(math.isfinite(m["train_loss"]) for m in tr)
            and all(math.isfinite(m["val_loss"]) for m in va),
            "mean_iterations_per_second": float(np.mean([m["iterations_per_second"] for m in tr])) if tr else None,
            "mean_tokens_per_second": float(np.mean([m["tokens_per_second"] for m in tr])) if tr else None,
            "adapter_file": rel(adapter_dir / "adapters.safetensors"),
            "adapter_sha256": sha256_file(adapter_dir / "adapters.safetensors"),
            "checkpoints": sorted(p.name for p in adapter_dir.glob("0*_adapters.safetensors")),
        }
        summary["checkpoint_dirs"] = make_checkpoint_dirs(adapter_dir)
        (adapter_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
    log_f.close()


def make_checkpoint_dirs(adapter_dir):
    """checkpoints/itNNNN/{adapter_config.json, adapters.safetensors -> ../../NNNNNNN_adapters.safetensors}
    so that each checkpoint can be loaded with mlx_lm.load(..., adapter_path=...)."""
    out = {}
    for ck in sorted(adapter_dir.glob("0*_adapters.safetensors")):
        it = int(ck.name.split("_")[0])
        d = adapter_dir / "checkpoints" / f"it{it:04d}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "adapter_config.json").write_text((adapter_dir / "adapter_config.json").read_text())
        link = d / "adapters.safetensors"
        if not link.exists():
            link.symlink_to(Path("../..") / ck.name)
        out[f"it{it:04d}"] = {"dir": rel(d), "sha256": sha256_file(link)}
    return out


if __name__ == "__main__":
    main()
