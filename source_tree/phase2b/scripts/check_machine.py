"""Record the machine that is about to run Phase 2B. Does not train.

Exit status is 0 when --role matches this machine's memory and, if a hostname was
already verified for that role, the hostname. Unverified roles are reported as such.
"""

import argparse
import json
import importlib.metadata as md
import os
import platform
import shutil
import socket
import stat
import subprocess
from pathlib import Path

import yaml

from p2b_common import (EXPECTED_REPO, EXPECTED_REVISION, P2B, ROOT, common, dumpj, load_machines)

DATALESS = getattr(stat, "SF_DATALESS", 0x40000000)


def memory_gb():
    raw = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True).stdout.strip()
    return int(raw) / (1024 ** 3)


def chip():
    return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                          check=True).stdout.strip()


def cloud_flags(path):
    resolved = str(Path(path).expanduser().resolve())
    return {"path": resolved,
            "inside_dropbox": ("/Dropbox/" in resolved) or ("/CloudStorage/Dropbox" in resolved),
            "inside_icloud": ("Mobile Documents" in resolved) or ("com~apple~CloudDocs" in resolved)}


def dataless_files(roots, limit=50):
    hits = []
    n = 0
    paths = []
    for root in roots:
        root = Path(root)
        if root.is_file():
            paths.append(root)
        elif root.exists():
            paths.extend(p for p in root.rglob("*") if p.is_file() and not p.is_symlink())
    for p in paths:
        n += 1
        try:
            flags = p.stat().st_flags
        except (AttributeError, OSError):
            continue
        if flags & DATALESS:
            hits.append(str(p))
            if len(hits) >= limit:
                break
    return n, hits


def collect():
    import mlx.core as mx
    ecfg = common.load_experiment_config("configs/experiment.yaml")
    model_path = common.resolve_model_path(ecfg["model"]["repo_id"], ecfg["model"]["revision"])
    du = shutil.disk_usage(ROOT)
    home = Path.home()
    info = {
        "created_at_utc": common.now_utc(),
        "hostname": socket.gethostname(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "chip": chip(),
        "memory_gb": round(memory_gb(), 2),
        "disk_free_gb": round(du.free / 1e9, 1),
        "repo": cloud_flags(ROOT),
        "home": cloud_flags(home),
        "local_work_root": cloud_flags(Path(yaml.safe_load((P2B / "configs/machines.yaml").read_text())["local_work_root"])),
        "packages": {p: md.version(p) for p in ["mlx", "mlx-lm", "transformers", "numpy", "pandas", "scipy",
                                                 "matplotlib", "safetensors"]},
        "metal_available": bool(mx.metal.is_available()),
        "device_info": mx.device_info() if hasattr(mx, "device_info") else None,
        "model": {"repo_id": ecfg["model"]["repo_id"], "revision": ecfg["model"]["revision"],
                  "snapshot": model_path,
                  "matches_phase2a_pin": ecfg["model"]["repo_id"] == EXPECTED_REPO
                  and ecfg["model"]["revision"] == EXPECTED_REVISION},
    }
    n, hits = dataless_files([
        P2B / "data", P2B / "configs", ROOT / "data/processed/wat_plans/main_v2.csv",
        ROOT / "phase2a/data/splits", ROOT / "phase2a/prompts", ROOT / "prompts/rating_v1.txt",
        Path(model_path),
    ])
    info["dataless_scan"] = {"files_scanned": n, "dataless_count": len(hits), "examples": hits[:10]}
    return info


def role_ok(info, role, machines):
    spec = machines["roles"][role]
    problems = []
    if abs(info["memory_gb"] - spec["expected_memory_gb"]) > 2:
        problems.append(f"memory {info['memory_gb']} GB, {role} expects {spec['expected_memory_gb']} GB")
    if spec["expected_chip_contains"] not in info["chip"]:
        problems.append(f"chip {info['chip']!r} does not contain {spec['expected_chip_contains']!r}")
    if spec.get("verified_hostname") and spec["verified_hostname"] != info["hostname"]:
        problems.append(f"hostname {info['hostname']} != verified {spec['verified_hostname']}")
    if info["local_work_root"]["inside_dropbox"] or info["local_work_root"]["inside_icloud"]:
        problems.append(f"local work root is inside cloud storage: {info['local_work_root']['path']}")
    if not info["model"]["matches_phase2a_pin"]:
        problems.append("model revision does not match the Phase 2A pin")
    if not info["metal_available"]:
        problems.append("Metal is not available")
    if info["dataless_scan"]["dataless_count"]:
        problems.append(f"dataless files present: {info['dataless_scan']['examples']}")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["work", "home"])
    a = ap.parse_args()
    info = collect()
    machines = load_machines()
    out = P2B / "data/audit" / f"machine_{info['hostname']}.json"
    if out.exists():
        prev = json.loads(out.read_text())
        info["role_checks"] = prev.get("role_checks", {})
    else:
        info["role_checks"] = {}
    if a.role:
        problems = role_ok(info, a.role, machines)
        info["role_requested"] = a.role
        info["role_problems"] = problems
        info["role_checks"][a.role] = {"problems": problems, "passed": not problems,
                                       "checked_at_utc": info["created_at_utc"]}
    dumpj(info, out)
    print(f"wrote {out}")
    print(f"hostname={info['hostname']} memory_gb={info['memory_gb']} chip={info['chip']} "
          f"disk_free_gb={info['disk_free_gb']} metal={info['metal_available']} "
          f"model_pin={info['model']['matches_phase2a_pin']} dataless={info['dataless_scan']['dataless_count']}")
    print(f"repo_dropbox={info['repo']['inside_dropbox']} repo_icloud={info['repo']['inside_icloud']}")
    if a.role and info["role_problems"]:
        print("ROLE CHECK FAILED:")
        for p in info["role_problems"]:
            print(" -", p)
        if a.role == "home":
            print("Home-machine software and files were not verified by a passing check.")
        raise SystemExit(1)
    if a.role:
        print(f"role {a.role} matches this machine")


if __name__ == "__main__":
    main()
