"""Shared paths and helpers for Phase 2A. Reuses scripts/common.py from the pilot."""

import json
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
P2A = ROOT / "phase2a"
sys.path.insert(0, str(ROOT / "scripts"))

import common  # noqa: E402  (pilot helpers: model loading, generation, parsing, resumable JSONL)

def _path_from_env(var, default):
    """Optional override used by Phase 2B. Unset or empty keeps the Phase 2A path.

    Phase 2B stores new seed data outside phase2a/. train.py and evaluate.py read
    these module-level paths, so a child process exports P2A_CONFIG / P2A_DATA.
    Phase 2A commands do not set the variables and are unchanged.
    """
    raw = os.environ.get(var, "").strip()
    if not raw:
        return default
    return Path(raw).expanduser()


CONFIG_PATH = _path_from_env("P2A_CONFIG", P2A / "configs/phase2a.yaml")
DATA = _path_from_env("P2A_DATA", P2A / "data")
CONDITIONS = ["sm_full", "shuffled_full", "sm_reduced", "shuffled_reduced", "control_a", "control_b"]
SM11 = ["Auditory", "Gustatory", "Haptic", "Interoceptive", "Olfactory", "Visual",
        "Foot_leg", "Hand_arm", "Head", "Mouth", "Torso"]
SM4 = ["Gustatory", "Visual", "Head", "Torso"]
SM7 = [d for d in SM11 if d not in SM4]


def load_cfg():
    return yaml.safe_load(CONFIG_PATH.read_text())


def exp_cfg(cfg=None):
    cfg = cfg or load_cfg()
    return common.load_experiment_config(cfg["experiment_config"])


def read_prompt(path):
    return common.read_prompt(path)


def dumpj(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n")


def adapter_dir(seed_id, cond):
    return P2A / "adapters" / seed_id / cond


def checkpoint_file(seed_id, cond, it):
    return adapter_dir(seed_id, cond) / f"{it:07d}_adapters.safetensors"


def checkpoint_dir(seed_id, cond, it):
    """Loadable dir (adapter_config.json + adapters.safetensors symlink) for mlx_lm.load(adapter_path=...)."""
    return adapter_dir(seed_id, cond) / "checkpoints" / f"it{it:04d}"
