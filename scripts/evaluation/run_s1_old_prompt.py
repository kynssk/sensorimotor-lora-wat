"""Old-prompt auxiliary evaluation for the existing Phase 2A s1 adapters.

Reads phase2a/adapters/s1. Writes only under phase2b/results/s1.
Does not train, and does not modify phase2a.
"""

import json
import os
import socket
import subprocess
import sys

from p2b_common import OLD_PROMPT_TASK, P2A, P2B, ROOT, common, dumpj
from run_seed import ORDER, acquire_lock, release_lock

ITERS = (200, 1500)


def main():
    adapters = (P2A / "adapters").resolve()
    results = (P2B / "results").resolve()
    if not str(adapters).startswith(str((P2A / "adapters").resolve())):
        raise SystemExit(f"refusing adapter root {adapters}")
    missing = []
    for cond in ORDER:
        for it in ITERS:
            ckpt = adapters / "s1" / cond / "checkpoints" / f"it{it:04d}" / "adapters.safetensors"
            if not ckpt.is_file():
                missing.append(str(ckpt))
    if missing:
        raise SystemExit("missing s1 checkpoints:\n" + "\n".join(missing))
    status_dir = P2B / "status"
    status_path = status_dir / "s1_old_prompt.json"
    log_path = P2B / "logs" / "s1_old_prompt.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lock_payload = {"seed_id": "s1_old_prompt", "hostname": socket.gethostname(),
                    "pid": os.getpid(), "role": "work", "mode": "s1_old_prompt",
                    "started_utc": common.now_utc()}
    gpu_lock = acquire_lock(status_dir / "locks" / "gpu.json", lock_payload)
    status = {}
    if status_path.exists():
        status = json.loads(status_path.read_text())
    status.setdefault("steps", {})
    status.update({"mode": "s1_old_prompt", "adapters": str(adapters), "results": str(results),
                   "note": "reads Phase 2A s1 adapters; does not retrain"})
    log = open(log_path, "a")
    try:
        for cond in ORDER:
            for it in ITERS:
                name = f"oldprompt:{cond}:it{it}"
                if status["steps"].get(name, {}).get("state") == "done":
                    print(f"SKIP {name}", flush=True)
                    continue
                cmd = [sys.executable, str(P2B / "scripts/evaluate_old_prompt.py"),
                       "--model", cond, "--seed-id", "s1", "--iteration", str(it),
                       "--results-root", str(results), "--adapters-root", str(adapters)]
                out = results / "s1" / cond / f"it{it:04d}" / OLD_PROMPT_TASK
                if not str(out.resolve()).startswith(str(results)):
                    raise SystemExit(f"old-prompt output escaped phase2b/results: {out}")
                ok = False
                for attempt in range(2):
                    log.write(f"[{common.now_utc()}] >>> {name} attempt {attempt + 1}\n")
                    log.flush()
                    rc = subprocess.run(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT).returncode
                    if rc == 0:
                        ok = True
                        break
                if not ok:
                    status["steps"][name] = {"state": "failed", "cmd": cmd}
                    dumpj(status, status_path)
                    raise SystemExit(f"{name} failed twice; see {log_path}")
                status["steps"][name] = {"state": "done", "finished_utc": common.now_utc(), "output": str(out)}
                dumpj(status, status_path)
                print(f"DONE {name}", flush=True)
        log.write(f"[{common.now_utc()}] S1 OLD PROMPT DONE\n")
    finally:
        log.close()
        release_lock(gpu_lock, lock_payload)


if __name__ == "__main__":
    main()
