"""Run the approved Phase 2B computation on the work machine only.

Order: s1 old-prompt auxiliary evaluation, then s2, s3, s4, s5.
One GPU job at a time. Training settings, seeds, and the analysis plan are not modified.
A second copy of this script refuses to start while the first is alive.
"""

import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

from p2b_common import NEW_SEEDS, P2B, ROOT, common, dumpj, load_machines
from run_seed import acquire_lock, release_lock

MIN_FREE_BYTES = 40 * 10**9


def free_bytes(path):
    path = Path(path).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free


def main():
    host = socket.gethostname()
    machines = load_machines()
    work = machines["roles"]["work"]
    if list(work["seeds"]) != list(NEW_SEEDS):
        raise SystemExit(f"work seeds {work['seeds']} are not s2–s5; refusing to start")
    if machines["roles"]["home"]["seeds"]:
        raise SystemExit("home role still has seeds assigned; this approved run uses the work machine only")
    if work.get("verified_hostname") and work["verified_hostname"] != host:
        raise SystemExit(f"hostname {host} != {work['verified_hostname']}")
    local_root = Path(os.path.expanduser(machines["local_work_root"])) / host
    repo_free = free_bytes(ROOT)
    local_free = free_bytes(local_root)
    print(f"hostname={host} repo_free_gb={repo_free / 1e9:.1f} local_free_gb={local_free / 1e9:.1f}", flush=True)
    if min(repo_free, local_free) < MIN_FREE_BYTES:
        raise SystemExit(f"need at least {MIN_FREE_BYTES / 1e9:.0f} GB free on the repo volume and {local_root}")
    check = subprocess.run([sys.executable, str(P2B / "scripts/check_machine.py"), "--role", "work"], cwd=str(ROOT))
    if check.returncode != 0:
        raise SystemExit("check_machine --role work failed; main run not started")

    lock_payload = {"seed_id": "main_work", "hostname": host, "pid": os.getpid(), "role": "work",
                    "mode": "main_sequence", "started_utc": common.now_utc()}
    seq_lock = acquire_lock(P2B / "status" / "locks" / "sequencer.json", lock_payload)
    log_path = P2B / "logs" / "main_work.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        steps = [("s1_old_prompt", [sys.executable, str(P2B / "scripts/run_s1_old_prompt.py")])]
        for seed_id in NEW_SEEDS:
            steps.append((seed_id, [sys.executable, str(P2B / "scripts/run_seed.py"),
                                    "--seed-id", seed_id, "--role", "work", "--confirm-main"]))
        with open(log_path, "a") as log:
            log.write(f"[{common.now_utc()}] START host={host} free_repo={repo_free} free_local={local_free}\n")
            for name, cmd in steps:
                log.write(f"[{common.now_utc()}] >>> {name}\n")
                log.flush()
                print(f"START {name}", flush=True)
                rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
                log.write(f"[{common.now_utc()}] <<< {name} rc={rc}\n")
                log.flush()
                if rc != 0:
                    print(f"PHASE2B_MAIN_FAILED {name} rc={rc}", flush=True)
                    dumpj({"status": "failed", "step": name, "returncode": rc, "utc": common.now_utc()},
                          P2B / "status" / "main_work.json")
                    raise SystemExit(rc)
                print(f"FINISHED {name}", flush=True)
            log.write(f"[{common.now_utc()}] PHASE2B_MAIN_DONE\n")
        dumpj({"status": "done", "seeds": ["s1_old_prompt"] + list(NEW_SEEDS), "utc": common.now_utc()},
              P2B / "status" / "main_work.json")
        print("PHASE2B_MAIN_DONE", flush=True)
    finally:
        release_lock(seq_lock, lock_payload)


if __name__ == "__main__":
    main()
