"""Sequential Phase 2A pipeline (one heavy GPU job at a time). Safe to re-run: every step resumes / skips.

  caffeinate -dimsu .venv/bin/python phase2a/scripts/run_pipeline.py [--seed-id s1]

Order: baseline evaluation (it0) -> for each condition: train 1500 iterations -> evaluate its checkpoints.
Status: phase2a/status/pipeline_status_<seed>.json ; log: phase2a/logs/pipeline_<seed>.log
A failing step is retried once; a second failure stops the pipeline and is recorded in the status file.
"""

import argparse
import json
import subprocess
import sys
import time

from evaluate import planned_jobs
from p2a_common import P2A, common, dumpj, load_cfg

ORDER = ["sm_reduced", "shuffled_reduced", "control_a", "control_b", "sm_full", "shuffled_full"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-id", default="s1")
    a = ap.parse_args()
    cfg = load_cfg()
    jobs = planned_jobs(cfg)
    steps = [("eval", "baseline", 0)]
    for c in ORDER:
        steps.append(("train", c, None))
        for it in sorted({i for m, i, _ in jobs if m == c}):
            steps.append(("eval", c, it))
    status_path = P2A / f"status/pipeline_status_{a.seed_id}.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {"steps": {}}
    status["pipeline_started_utc"] = status.get("pipeline_started_utc", common.now_utc())
    status.setdefault("sessions", []).append(common.now_utc())
    log = open(P2A / f"logs/pipeline_{a.seed_id}.log", "a")
    py = sys.executable
    for kind, model, it in steps:
        name = f"{kind}:{model}" + (f":it{it}" if it is not None else "")
        st = status["steps"].get(name, {})
        if st.get("state") == "done":
            continue
        if kind == "train":
            cmd = [py, str(P2A / "scripts/train.py"), "--condition", model, "--seed-id", a.seed_id]
        else:
            cmd = [py, str(P2A / "scripts/evaluate.py"), "--model", model, "--iteration", str(it), "--seed-id", a.seed_id]
        for attempt in range(2):
            st.update({"state": "running", "attempt": attempt + 1, "started_utc": common.now_utc(), "cmd": cmd})
            status["steps"][name] = st
            dumpj(status, status_path)
            log.write(f"[{common.now_utc()}] >>> {name} (attempt {attempt + 1})\n")
            log.flush()
            t0 = time.perf_counter()
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(P2A / "scripts")).returncode
            st.update({"returncode": rc, "seconds": time.perf_counter() - t0, "finished_utc": common.now_utc()})
            if rc == 0:
                st["state"] = "done"
                break
            st.setdefault("failures", []).append({"attempt": attempt + 1, "returncode": rc, "utc": common.now_utc()})
        status["steps"][name] = st
        dumpj(status, status_path)
        if st["state"] != "done":
            st["state"] = "failed"
            dumpj(status, status_path)
            log.write(f"[{common.now_utc()}] STOP: {name} failed twice\n")
            raise SystemExit(f"{name} failed twice; see {log.name}")
    status["pipeline_finished_utc"] = common.now_utc()
    dumpj(status, status_path)
    log.write(f"[{common.now_utc()}] ALL STEPS DONE\n")


if __name__ == "__main__":
    main()
