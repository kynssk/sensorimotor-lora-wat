"""Paths and frozen constants for Phase 2B. Reads Phase 2A; writes only under phase2b/."""

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
P2A = ROOT / "phase2a"
P2A2 = ROOT / "phase2a2"
P2B = ROOT / "phase2b"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(P2A / "scripts"))
sys.path.insert(0, str(P2A2 / "scripts"))

import common  # noqa: E402

CONFIG_PATH = P2B / "configs/phase2b.yaml"
MACHINES_PATH = P2B / "configs/machines.yaml"
DATA = P2B / "data"
CONDITIONS = ["sm_full", "shuffled_full", "sm_reduced", "shuffled_reduced", "control_a", "control_b"]
SM11 = ["Auditory", "Gustatory", "Haptic", "Interoceptive", "Olfactory", "Visual",
        "Foot_leg", "Hand_arm", "Head", "Mouth", "Torso"]
SM4 = ["Gustatory", "Visual", "Head", "Torso"]
SM7 = [d for d in SM11 if d not in SM4]
PRIMARY = [("sm_reduced", "shuffled_reduced"), ("sm_reduced", "control_a"),
           ("sm_reduced", "control_b"), ("sm_full", "shuffled_full")]
MASTER = 20261220
S1_HISTORICAL = {"presentation_order": 20261214, "lora_init": 20261214, "shuffle_derangement": 20261213}
NEW_SEEDS = ["s2", "s3", "s4", "s5"]
ALL_SEEDS = ["s1"] + NEW_SEEDS
STREAM = {"presentation_order": 1, "lora_init": 2, "shuffle_derangement": 3}
OLD_PROMPT_TASK = "rating__sm11_old__test"
EXPECTED_REPO = "mlx-community/gemma-3-4b-it-4bit"
EXPECTED_REVISION = "93724907d4ed1745d2fe50baadf3b0b01a65abf2"


def load_cfg():
    return yaml.safe_load(CONFIG_PATH.read_text())


def load_machines():
    return yaml.safe_load(MACHINES_PATH.read_text())


def derived_rng(seed_index, stream):
    """Deterministic Phase 2B stream value.

    seed_index is 2, 3, 4, or 5. stream is 1 (presentation order), 2 (LoRA init),
    or 3 (shuffle derangement). s1 is not produced by this function.
    """
    if seed_index not in (2, 3, 4, 5):
        raise ValueError(seed_index)
    if stream not in (1, 2, 3):
        raise ValueError(stream)
    return MASTER + 1000 * seed_index + stream


def seed_rngs(seed_id):
    if seed_id == "s1":
        return dict(S1_HISTORICAL)
    if seed_id not in NEW_SEEDS:
        raise ValueError(seed_id)
    k = int(seed_id[1:])
    return {name: derived_rng(k, stream) for name, stream in STREAM.items()}


def dumpj(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n")


def child_env(base=None):
    """Environment for Phase 2A train.py / evaluate.py so they read Phase 2B inputs."""
    import os
    env = dict(base or os.environ)
    env["P2A_CONFIG"] = str(CONFIG_PATH)
    env["P2A_DATA"] = str(DATA)
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl")
    return env


def assert_under(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    if path != root and root not in path.parents:
        raise SystemExit(f"{path} is outside {root}")
    return path
