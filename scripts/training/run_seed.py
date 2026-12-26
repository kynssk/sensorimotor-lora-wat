"""One Phase 2B seed, one GPU job at a time.

Main training does not start unless --confirm-main is passed. This preparation
session must not pass that flag. --smoke writes only under phase2b/smoke/pipeline
and is not the experiment.

  python phase2b/scripts/run_seed.py --seed-id s2                         # refuses
  python phase2b/scripts/run_seed.py --seed-id s2 --smoke --role work     # short pipeline
  python phase2b/scripts/run_seed.py --seed-id s2 --role work --confirm-main
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from check_machine import chip, memory_gb
from p2b_common import (DATA, NEW_SEEDS, P2A, P2B, ROOT, assert_under, child_env, common, dumpj, load_cfg,
                        load_machines, seed_rngs)
from sync_bundle import sync_tree

ORDER = ["sm_reduced", "shuffled_reduced", "control_a", "control_b", "sm_full", "shuffled_full"]
OWN = {"sm_full": "sm11", "shuffled_full": "sm11", "sm_reduced": "sm4", "shuffled_reduced": "sm4",
       "control_a": "ctrl_a", "control_b": "ctrl_b"}


def pid_alive(pid):
    try:
        os.kill(int(pid), 0)
    except (OSError, TypeError, ValueError):
        return False
    return True


def acquire_lock(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = json.loads(path.read_text())
        same_host = old.get("hostname") == payload["hostname"]
        if same_host and not pid_alive(old.get("pid")):
            payload["reclaimed_from"] = {"pid": old.get("pid"), "started_utc": old.get("started_utc")}
        elif not (same_host and old.get("pid") == payload["pid"]):
            raise SystemExit(f"lock held, refusing to start: {path} {old}")
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def release_lock(path, payload):
    path = Path(path)
    if not path.exists():
        return
    old = json.loads(path.read_text())
    if old.get("pid") == payload["pid"] and old.get("hostname") == payload["hostname"]:
        path.unlink()


def preflight(seed_id):
    if seed_rngs(seed_id) != load_cfg()["training_seeds"][seed_id]:
        raise SystemExit(f"{seed_id} config does not match the derivation rule")
    need = DATA / "lora" / seed_id / "sm_full" / "train.jsonl"
    if not need.exists():
        raise SystemExit(f"missing {need}. Run phase2b/scripts/prepare_seeds.py first.")
    env = child_env()
    code = ("import sys; sys.path.insert(0, 'phase2a/scripts'); import p2a_common; "
            "print(p2a_common.DATA); print(p2a_common.CONFIG_PATH)")
    out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env, capture_output=True, text=True, check=True)
    lines = out.stdout.strip().splitlines()
    if not lines[0].endswith(str(DATA)) or not lines[1].endswith(str(P2B / "configs/phase2b.yaml")):
        raise SystemExit(f"child data path override failed: {lines}")
    bare = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                          env={k: v for k, v in os.environ.items() if k not in ("P2A_DATA", "P2A_CONFIG")},
                          capture_output=True, text=True, check=True)
    bare_lines = bare.stdout.strip().splitlines()
    if not bare_lines[0].endswith(str(P2A / "data")):
        raise SystemExit(f"Phase 2A default DATA was changed: {bare_lines}")
    return env


def authorize(seed_id, role, override):
    machines = load_machines()
    if role not in machines["roles"]:
        raise SystemExit(f"unknown role {role}")
    allowed = machines["roles"][role]["seeds"]
    info = {"hostname": socket.gethostname(), "memory_gb": memory_gb(), "chip": chip(),
            "model": {"matches_phase2a_pin": True}, "metal_available": True,
            "dataless_scan": {"dataless_count": 0, "examples": []},
            "local_work_root": {"inside_dropbox": False, "inside_icloud": False, "path": ""}}
    # Full machine record is written by check_machine.py. Here we enforce the assignment.
    problems = []
    if seed_id not in allowed:
        problems.append(f"{seed_id} is not assigned to {role} ({allowed})")
    if abs(info["memory_gb"] - machines["roles"][role]["expected_memory_gb"]) > 2:
        problems.append(f"memory {info['memory_gb']:.0f} GB does not match role {role}")
    host = machines["roles"][role].get("verified_hostname")
    if host and host != info["hostname"]:
        problems.append(f"hostname {info['hostname']} != verified {host}")
    if problems and not override:
        raise SystemExit("assignment refused:\n- " + "\n- ".join(problems))
    return info


def sync_completed(name, adapters, results, seed_id):
    """Copy one finished step from the local work directory into phase2b/.

    Checksums must match. A different existing file is left untouched and stops the run.
    """
    if name.startswith("train:"):
        cond = name.split(":")[1]
        src, dst = Path(adapters) / seed_id / cond, P2B / "adapters" / seed_id / cond
    elif name.startswith("eval:") or name.startswith("oldprompt:"):
        src, dst = Path(results) / seed_id, P2B / "results" / seed_id
    else:
        return None
    if not src.exists():
        raise SystemExit(f"nothing to sync for {name}: {src}")
    manifest = sync_tree(src, dst)
    out = P2B / "status" / "sync" / f"{seed_id}_{name.replace(':', '_')}.json"
    # The per-file hash list is useful, but keep the status file itself.
    dumpj(manifest, out)
    if manifest["status"] != "ok":
        raise SystemExit(f"sync conflict for {name}: {manifest['conflicts'][:8]}")
    return manifest


def smoke_tasks(model):
    if model == "baseline":
        return ["rating__sm11__valid", "rating__sm4__test", "rating__ctrl_a__valid", "rating__ctrl_b__valid", "wat", "if"]
    tasks = [f"rating__{OWN[model]}__valid", "rating__sm11__test", "wat", "if"]
    # sm_full / shuffled_full own-task test is already rating__sm11__test.
    return list(dict.fromkeys(tasks))


def commands_for(seed_id, smoke, adapters, results):
    py = sys.executable
    train = str(P2A / "scripts/train.py")
    ev = str(P2A / "scripts/evaluate.py")
    old = str(P2B / "scripts/evaluate_old_prompt.py")
    steps = []
    # Baseline generation is shared. Smoke still generates 3 items into the smoke tree.
    if smoke:
        steps.append(("eval:baseline:it0", [py, ev, "--model", "baseline", "--iteration", "0", "--seed-id", seed_id,
                                            "--results-root", str(results), "--tasks", *smoke_tasks("baseline"),
                                            "--limit", "3"]))
        steps.append(("oldprompt:baseline:it0", [py, old, "--model", "baseline", "--seed-id", seed_id,
                                                 "--iteration", "0", "--results-root", str(results), "--limit", "3"]))
    else:
        steps.append(("eval:baseline:it0", None))  # reused; not re-run
        steps.append(("oldprompt:baseline:it0", None))
    for cond in ORDER:
        tcmd = [py, train, "--condition", cond, "--seed-id", seed_id, "--out-root", str(adapters)]
        if smoke:
            tcmd += ["--iters", "2", "--checkpoints", "2", "--val-at", "0", "2", "--valid-limit", "4",
                     "--resume-every", "2"]
        steps.append((f"train:{cond}", tcmd))
        if smoke:
            steps.append((f"eval:{cond}:it2", [py, ev, "--model", cond, "--iteration", "2", "--seed-id", seed_id,
                                              "--results-root", str(results), "--adapters-root", str(adapters),
                                              "--limit", "3", "--extra-tasks", *smoke_tasks(cond)]))
            steps.append((f"oldprompt:{cond}:it2", [py, old, "--model", cond, "--seed-id", seed_id, "--iteration", "2",
                                                   "--results-root", str(results), "--adapters-root", str(adapters),
                                                   "--limit", "3", "--allow-unplanned-iteration"]))
        else:
            cfg = load_cfg()
            evcfg = cfg["evaluation"]
            its = sorted(set(evcfg["valid_iterations"] + evcfg["test_iterations"] + evcfg["wat_iterations"]
                             + evcfg["if_iterations"] + evcfg["recall_iterations"]) - {0})
            for it in its:
                steps.append((f"eval:{cond}:it{it}", [py, ev, "--model", cond, "--iteration", str(it),
                                                     "--seed-id", seed_id, "--results-root", str(results),
                                                     "--adapters-root", str(adapters)]))
                if it in cfg["phase2b"]["old_prompt_iterations"]:
                    steps.append((f"oldprompt:{cond}:it{it}", [py, old, "--model", cond, "--seed-id", seed_id,
                                                              "--iteration", str(it), "--results-root", str(results),
                                                              "--adapters-root", str(adapters)]))
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-id", required=True)
    ap.add_argument("--role", choices=["work", "home"])
    ap.add_argument("--confirm-main", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--print-plan", action="store_true")
    ap.add_argument("--override-assignment", action="store_true")
    a = ap.parse_args()
    if a.seed_id not in NEW_SEEDS:
        raise SystemExit(f"{a.seed_id} is not a new Phase 2B seed. s1 stays in phase2a/ and is not retrained.")
    if a.smoke and a.confirm_main:
        raise SystemExit("smoke and --confirm-main cannot be combined")
    if a.print_plan:
        local = Path(os.path.expanduser(load_machines()["local_work_root"])) / "<hostname>" / a.seed_id
        steps = commands_for(a.seed_id, smoke=False, adapters=local / "adapters", results=local / "results")
        print(f"# work root (not Dropbox): {local}")
        print(f"# after each completed step, sync into {P2B / 'adapters'} and {P2B / 'results'} if those paths differ")
        for name, cmd in steps:
            print(name, "REUSED" if cmd is None else " ".join(cmd))
        return
    if not a.smoke and not a.confirm_main:
        print("Refusing to start main training without --confirm-main.")
        print("Smoke output is not a substitute. See phase2b/docs/prerun_report_ja.md.")
        raise SystemExit(2)

    role = a.role
    if role is None:
        mem = memory_gb()
        role = "work" if abs(mem - 64) <= 2 else ("home" if abs(mem - 48) <= 2 else None)
        if role is None and not a.override_assignment:
            raise SystemExit(f"memory {mem:.0f} GB matches neither work (64) nor home (48); pass --role")
    info = authorize(a.seed_id, role, a.override_assignment)
    env = preflight(a.seed_id)

    if a.smoke:
        root = assert_under(P2B / "smoke" / "pipeline", P2B / "smoke")
        adapters, results, status_dir = root / "adapters", root / "results", root / "status"
        log_path = root / "logs" / f"pipeline_{a.seed_id}.log"
    else:
        host = info["hostname"]
        local = Path(os.path.expanduser(load_machines()["local_work_root"])) / host / a.seed_id
        # Never train into a cloud-synced work directory.
        from check_machine import cloud_flags
        flags = cloud_flags(local)
        if flags["inside_dropbox"] or flags["inside_icloud"]:
            raise SystemExit(f"work directory is inside cloud storage: {flags['path']}")
        adapters, results = local / "adapters", local / "results"
        status_dir = P2B / "status"
        log_path = P2B / "logs" / f"pipeline_{a.seed_id}.log"
        assert_under(adapters, local)

    status_path = status_dir / f"pipeline_status_{a.seed_id}.json"
    status_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lock_payload = {"seed_id": a.seed_id, "hostname": info["hostname"], "pid": os.getpid(), "role": role,
                    "mode": "smoke" if a.smoke else "main", "started_utc": common.now_utc()}
    gpu_lock = acquire_lock(status_dir / "locks" / "gpu.json", lock_payload)
    try:
        seed_lock = acquire_lock(status_dir / "locks" / f"{a.seed_id}.json", lock_payload)
    except SystemExit:
        release_lock(gpu_lock, lock_payload)
        raise
    status = json.loads(status_path.read_text()) if status_path.exists() else {"steps": {}}
    status.update({"seed_id": a.seed_id, "mode": lock_payload["mode"], "hostname": info["hostname"],
                   "role": role, "adapters": str(adapters), "results": str(results)})
    status.setdefault("sessions", []).append(common.now_utc())
    log = open(log_path, "a")
    try:
        steps = commands_for(a.seed_id, a.smoke, adapters, results)
        for name, cmd in steps:
            st = status["steps"].get(name, {})
            if st.get("state") == "done":
                print(f"SKIP {name}", flush=True)
                log.write(f"[{common.now_utc()}] SKIP {name}\n")
                continue
            if st.get("state") == "finished_local" and not a.smoke:
                manifest = sync_completed(name, adapters, results, a.seed_id)
                st.update({"state": "done", "sync": {"status": manifest["status"], "n_copied": manifest["n_copied"],
                                                     "n_unchanged": manifest["n_unchanged"]},
                           "finished_utc": common.now_utc()})
                status["steps"][name] = st
                dumpj(status, status_path)
                print(f"SYNCED {name}", flush=True)
                continue
            if cmd is None:
                st = {"state": "done", "reused": True, "finished_utc": common.now_utc(),
                      "note": "baseline shared from Phase 2A / Phase 2A.2; not re-run"}
                status["steps"][name] = st
                dumpj(status, status_path)
                print(f"REUSED {name}", flush=True)
                continue
            for attempt in range(2):
                st = {"state": "running", "attempt": attempt + 1, "started_utc": common.now_utc(), "cmd": cmd,
                      "hostname": info["hostname"]}
                status["steps"][name] = st
                dumpj(status, status_path)
                log.write(f"[{common.now_utc()}] >>> {name} attempt {attempt + 1}\n")
                log.flush()
                t0 = time.perf_counter()
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT), env=env).returncode
                st.update({"returncode": rc, "seconds": time.perf_counter() - t0, "finished_utc": common.now_utc()})
                if rc == 0:
                    st["state"] = "finished_local"
                    break
                st.setdefault("failures", []).append({"attempt": attempt + 1, "returncode": rc})
            status["steps"][name] = st
            dumpj(status, status_path)
            if st["state"] != "finished_local":
                st["state"] = "failed"
                dumpj(status, status_path)
                raise SystemExit(f"{name} failed twice; see {log_path}")
            if not a.smoke:
                manifest = sync_completed(name, adapters, results, a.seed_id)
                st["sync"] = {"status": manifest["status"], "n_copied": manifest["n_copied"],
                              "n_unchanged": manifest["n_unchanged"]}
            st["state"] = "done"
            status["steps"][name] = st
            dumpj(status, status_path)
            print(f"DONE {name} ({st['seconds']:.1f}s)", flush=True)
        status["pipeline_finished_utc"] = common.now_utc()
        dumpj(status, status_path)
        log.write(f"[{common.now_utc()}] ALL STEPS DONE\n")
    finally:
        log.close()
        release_lock(gpu_lock, lock_payload)
        release_lock(seed_lock, lock_payload)


if __name__ == "__main__":
    main()
