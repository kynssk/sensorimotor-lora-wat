"""Bit-level resume check for s2 / sm_reduced. Writes only under phase2b/smoke/resume.

Two iterations, continuous versus stop-after 1 and resume. Not used as a result.
"""

import json
import subprocess
import sys

from p2b_common import P2A, P2B, ROOT, child_env, common, dumpj


def train(out, extra):
    cmd = [sys.executable, str(P2A / "scripts/train.py"), "--condition", "sm_reduced", "--seed-id", "s2",
           "--iters", "2", "--checkpoints", "1", "2", "--val-at", "0", "2", "--valid-limit", "4",
           "--resume-every", "1", "--out-root", str(out), *extra]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), env=child_env(), check=True)


def main():
    base = P2B / "smoke" / "resume"
    cont, part = base / "continuous", base / "interrupted"
    train(cont, [])
    train(part, ["--stop-after", "1"])
    train(part, [])
    report = {"checkpoints": {}, "created_at_utc": common.now_utc()}
    for it in (1, 2):
        name = f"{it:07d}_adapters.safetensors"
        a = cont / "s2" / "sm_reduced" / name
        b = part / "s2" / "sm_reduced" / name
        report["checkpoints"][name] = {"continuous": common.sha256_file(a), "interrupted": common.sha256_file(b),
                                       "identical": common.sha256_file(a) == common.sha256_file(b)}
    ba = (cont / "s2/sm_reduced/batches.jsonl").read_text()
    bb = (part / "s2/sm_reduced/batches.jsonl").read_text()
    report["batches_identical"] = ba == bb
    va = [json.loads(l) for l in open(cont / "s2/sm_reduced/metrics.jsonl") if '"kind": "val"' in l or True]
    # Compare validation losses by iteration.
    def vals(path):
        return {r["iteration"]: r["val_loss"] for r in map(json.loads, open(path)) if r.get("kind") == "val"}
    report["val_losses_continuous"] = vals(cont / "s2/sm_reduced/metrics.jsonl")
    report["val_losses_interrupted"] = vals(part / "s2/sm_reduced/metrics.jsonl")
    report["val_losses_identical"] = report["val_losses_continuous"] == report["val_losses_interrupted"]
    report["passed"] = all(v["identical"] for v in report["checkpoints"].values()) and report["batches_identical"] \
        and report["val_losses_identical"]
    dumpj(report, base / "resume_check.json")
    print(json.dumps({k: report[k] for k in ("checkpoints", "batches_identical", "val_losses_identical", "passed")},
                     indent=2))
    if not report["passed"]:
        raise SystemExit("resume check failed")


if __name__ == "__main__":
    main()
