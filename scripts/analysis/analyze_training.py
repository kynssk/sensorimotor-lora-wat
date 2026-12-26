"""Training curves, compute time / memory, checkpoint sizes, evaluation timing and multi-seed projections.

  python phase2a/scripts/analyze_training.py [--seed-id s1]
Outputs: phase2a/analysis/<seed>/training/{losses.csv, train_summary.csv, eval_timing.csv, projections.json}
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import planned_jobs
from p2a_common import CONDITIONS, P2A, load_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-id", default="s1")
    a = ap.parse_args()
    cfg = load_cfg()
    out = P2A / f"analysis/{a.seed_id}/training"
    out.mkdir(parents=True, exist_ok=True)
    rows, summ = [], []
    for c in CONDITIONS:
        d = P2A / "adapters" / a.seed_id / c
        if not (d / "metrics.jsonl").exists():
            continue
        M = [json.loads(l) for l in open(d / "metrics.jsonl")]
        for m in M:
            if m["kind"] in ("train", "val"):
                rows.append({"condition": c, **m})
        if (d / "train_summary.json").exists():
            s = json.loads((d / "train_summary.json").read_text())
            ck = s["checkpoints"]
            summ.append({"condition": c, "iterations": cfg["lora"]["iters"],
                         "train_step_hours": s["train_step_seconds"] / 3600,
                         "val_loss_hours": s["val_seconds_total"] / 3600,
                         "wall_hours_incl_loading": s["wall_seconds_since_start_incl_interruptions"] / 3600,
                         "mean_it_per_s": s["mean_iterations_per_second"],
                         "it_per_s_from_step_time": cfg["lora"]["iters"] / s["train_step_seconds"],
                         "mean_tokens_per_s": s["mean_tokens_per_second"], "peak_memory_gb": s["peak_memory_gb"],
                         "checkpoint_mb": np.mean([v["bytes"] for v in ck.values()]) / 1e6, "n_checkpoints": len(ck),
                         "final_train_loss": s["final_train_loss"], "resumed": len(s["resumed"]),
                         **{f"val_loss_it{k}": v for k, v in s["val_losses"].items()},
                         "batch_audit_ok": s["batch_audit"]["iterations_contiguous"]
                         and s["batch_audit"]["batch_words_match_schedule"]
                         and s["batch_audit"]["uses_per_example_min_max"] == [3, 3]
                         and s["batch_audit"]["examples_never_used"] == 0})
    pd.DataFrame(rows).to_csv(out / "losses.csv", index=False)
    S = pd.DataFrame(summ)
    S.to_csv(out / "train_summary.csv", index=False)

    ev = []
    sess = P2A / "results" / a.seed_id / "eval_sessions.jsonl"
    if sess.exists():
        for l in open(sess):
            r = json.loads(l)
            for t in r["tasks"]:
                ev.append({"model": r["model"], "iteration": r["iteration"], "model_load_s": r["model_load_seconds"],
                           **t})
    E = pd.DataFrame(ev)
    E.to_csv(out / "eval_timing.csv", index=False)

    proj = {}
    if len(S) == len(CONDITIONS) and len(E):
        E["task_type"] = E.task.str.replace(r"rating__(\w+?)__\w+", r"rating_\1", regex=True)
        sec_item = E[E.n_generated > 0].groupby("task_type").apply(
            lambda g: g.seconds.sum() / g.n_generated.sum()).to_dict()
        train_h = float(S.wall_hours_incl_loading.sum())
        jobs = planned_jobs(cfg)
        n_items = {"wat": 120, "if": 80}
        eval_s_trained, eval_s_base = 0.0, 0.0
        for m, it, t in jobs:
            tt = "wat" if t == "wat" else "if" if t == "if" else "rating_" + t.split("__")[1]
            n = n_items.get(t, 200)
            if m == "baseline":
                eval_s_base += n * sec_item[tt]
            else:
                eval_s_trained += n * sec_item[tt]
        n_sessions = len({(m, it) for m, it, _ in jobs if m != "baseline"})
        load_s = float(E.groupby(["model", "iteration"]).model_load_s.first().mean())
        eval_h_seed = (eval_s_trained + n_sessions * load_s) / 3600
        per_seed = train_h + eval_h_seed
        proj = {"measured": {"train_hours_6_conditions": train_h, "eval_hours_trained_checkpoints": eval_h_seed,
                             "eval_hours_baseline_once": eval_s_base / 3600, "sec_per_item": sec_item,
                             "model_load_seconds_mean": load_s},
                "phase1b2_estimate_recomputed": {
                    "it_per_s_reference": 0.254,
                    "train_hours_per_seed_6x1500": 6 * 1500 / 0.254 / 3600,
                    "note": "6 x 1500 / 0.254 / 3600 = 9.84 h per seed (report: ~30 h for 3 seeds, ~49 h for 5)"},
                "per_additional_seed_hours": per_seed,
                "seeds_3_total_hours_incl_phase2a": 3 * per_seed + eval_s_base / 3600,
                "seeds_5_total_hours_incl_phase2a": 5 * per_seed + eval_s_base / 3600,
                "seeds_3_additional_hours_after_phase2a": 2 * per_seed,
                "seeds_5_additional_hours_after_phase2a": 4 * per_seed}
        json.dump(proj, open(out / "projections.json", "w"), indent=2)
    print(S.round(3).T.to_string() if len(S) else "no finished training yet")
    print(json.dumps(proj, indent=1))


if __name__ == "__main__":
    main()
