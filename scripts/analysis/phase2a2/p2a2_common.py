"""Shared paths for Phase 2A.2 (reads Phase 2A outputs; never writes into phase2a/)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P2A = ROOT / "phase2a"
P2A2 = ROOT / "phase2a2"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(P2A / "scripts"))

import common  # noqa: E402

WORDS = ["Joy", "Surprise", "Sadness"]
CONDITIONS = ["sm_full", "shuffled_full", "sm_reduced", "shuffled_reduced", "control_a", "control_b"]
MODELS = ["baseline"] + CONDITIONS
FOUR = ["sm_reduced", "shuffled_reduced", "control_a", "control_b"]
CRITERIA = ["relaxed", "normal", "strict"]
PRIMARY = [("sm_reduced", "shuffled_reduced"), ("sm_reduced", "control_a"), ("sm_reduced", "control_b"),
           ("sm_full", "shuffled_full")]
SM4 = ["Gustatory", "Visual", "Head", "Torso"]
SM11 = ["Auditory", "Gustatory", "Haptic", "Interoceptive", "Olfactory", "Visual",
        "Foot_leg", "Hand_arm", "Head", "Mouth", "Torso"]
COLOR = {"baseline": "#8C8C8C", "sm_reduced": "#D55E00", "shuffled_reduced": "#CC79A7", "control_a": "#0072B2",
         "control_b": "#009E73", "sm_full": "#D55E00", "shuffled_full": "#CC79A7"}
LS = {c: "--" if c.endswith("_full") else "-" for c in COLOR}
MK = {"sm_reduced": "o", "shuffled_reduced": "s", "control_a": "^", "control_b": "D", "sm_full": "o",
      "shuffled_full": "s", "baseline": "o"}
LABEL = {"baseline": "Baseline", "sm_full": "SM full (11)", "shuffled_full": "Shuffled full (11)",
         "sm_reduced": "SM reduced (4)", "shuffled_reduced": "Shuffled reduced (4)",
         "control_a": "Control A", "control_b": "Control B"}
WCOL = {"Joy": "#E69F00", "Surprise": "#009E73", "Sadness": "#0072B2"}


def dumpj(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n")


def mfill(c):
    return "white" if c.endswith("_full") else COLOR[c]
