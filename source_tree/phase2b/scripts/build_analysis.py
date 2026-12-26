"""Build Phase 2B analysis tables from saved outputs. No model inference."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from p2b_common import ALL_SEEDS, CONDITIONS, NEW_SEEDS, P2A, P2A2, P2B, PRIMARY, ROOT, dumpj
from analyze_multiseed import (contrast_frame, pairwise_values, seed_metric_table, write_family)
from score_rating import score_raw

sys.path.insert(0, str(P2A / "scripts"))
sys.path.insert(0, str(P2A2 / "scripts"))
from wat_analysis import coords, load_trials  # noqa: E402
from analyze_wat_detail import pairwise, pattern_decomposition, relative_positions, spatial_spread, word_stats  # noqa: E402

WAT_IT = [0, 200, 500, 1000, 1500]
CURVE_IT = [200, 500, 1000, 1500]
CRITERIA = ["relaxed", "normal", "strict"]


def baseline_trials():
    T = load_trials(P2A / "results/s1")
    return T[T.model == "baseline"].copy()


def build_trials():
    base = baseline_trials()
    frames = {"s1": pd.read_csv(P2A / "analysis/s1/wat/trials.csv")}
    for seed in NEW_SEEDS:
        trained = load_trials(P2B / "results" / seed)
        if (trained.model == "baseline").any():
            raise SystemExit(f"{seed} unexpectedly contains baseline WAT rows")
        T = pd.concat([base, trained], ignore_index=True)
        out = P2B / "analysis" / seed / "wat"
        out.mkdir(parents=True, exist_ok=True)
        T.drop(columns=["response"], errors="ignore").to_csv(out / "trials.csv", index=False)
        frames[seed] = T
    return frames


def validity_table(frames):
    rows = []
    for seed, T in frames.items():
        for (model, it), d in T.groupby(["model", "iteration"]):
            for crit in CRITERIA:
                rows.append({"seed": seed, "model": model, "iteration": int(it), "criterion": crit,
                             "n_trials": int(len(d)), "n_valid": int(d[f"valid_{crit}"].sum()),
                             "valid_rate": float(d[f"valid_{crit}"].mean())})
    return pd.DataFrame(rows)


def curve_table(frames):
    rows = []
    for seed, T in frames.items():
        for model in ["baseline"] + CONDITIONS:
            for it in WAT_IT:
                use_it = 0 if model == "baseline" else it
                if model == "baseline" and it != 0:
                    continue
                d = T[(T.model == model) & (T.iteration == use_it)]
                for crit in CRITERIA:
                    v = coords(d, crit) if len(d) else d
                    if not len(v):
                        rows.append({"seed": seed, "model": model, "iteration": use_it, "criterion": crit,
                                     "n_valid": 0, "JoySad_y": np.nan, "JoySur_y": np.nan,
                                     "Joy_y": np.nan, "Surprise_y": np.nan, "Sadness_y": np.nan})
                        continue
                    rows.append({
                        "seed": seed, "model": model, "iteration": int(use_it), "criterion": crit,
                        "n_valid": int(len(v)),
                        "JoySad_y": float((v.Joy_y - v.Sadness_y).mean()),
                        "JoySur_y": float((v.Joy_y - v.Surprise_y).mean()),
                        "Joy_y": float(v.Joy_y.mean()), "Surprise_y": float(v.Surprise_y.mean()),
                        "Sadness_y": float(v.Sadness_y.mean()),
                    })
    return pd.DataFrame(rows)


def secondary_wat(frames, out):
    pieces = {k: [] for k in ("words", "pattern", "pairwise", "relative", "spatial")}
    for seed, T in frames.items():
        w = word_stats(T); w.insert(0, "seed", seed); pieces["words"].append(w)
        p = pattern_decomposition(T); p.insert(0, "seed", seed); pieces["pattern"].append(p)
        q = pairwise(T); q.insert(0, "seed", seed); pieces["pairwise"].append(q)
        _, rel = relative_positions(T); rel.insert(0, "seed", seed); pieces["relative"].append(rel)
        s = spatial_spread(T); s.insert(0, "seed", seed); pieces["spatial"].append(s)
    for name, parts in pieces.items():
        pd.concat(parts, ignore_index=True).to_csv(out / f"wat_{name}.csv", index=False)


def link_rating_inputs(seed):
    """Symlink new-prompt rating files only. Old-prompt files are scored separately."""
    src_root = P2B / "results" / seed
    dst_root = P2B / "analysis" / "_rating_input" / seed
    if dst_root.exists():
        for p in sorted(dst_root.rglob("*"), reverse=True):
            if p.is_symlink() or p.is_file():
                p.unlink()
            elif p.is_dir():
                p.rmdir()
    for f in src_root.glob("*/it*/rating__*/raw.jsonl"):
        if "sm11_old" in f.parts[-2]:
            continue
        dest = dst_root / f.relative_to(src_root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(f)
    return dst_root


def run_rating(seed):
    link_rating_inputs(seed)
    env = os.environ.copy()
    env["P2A_DATA"] = str(P2B / "data")
    env["P2A_CONFIG"] = str(P2B / "configs/phase2b.yaml")
    out = P2B / "analysis" / seed / "rating"
    cmd = [sys.executable, str(P2A / "scripts/analyze_rating.py"), "--seed-id", seed,
           "--results-root", str(P2B / "analysis" / "_rating_input"), "--out", str(out)]
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True, stdout=subprocess.DEVNULL)


def run_if(seed, results_root):
    out = P2B / "analysis" / seed / "if"
    cmd = [sys.executable, str(P2A / "scripts/analyze_if.py"), "--seed-id", seed,
           "--results-root", str(results_root), "--out", str(out)]
    subprocess.run(cmd, cwd=str(ROOT), check=True, stdout=subprocess.DEVNULL)


def score_old_and_new():
    rows = []
    # Shared baseline, both prompts.
    pairs = [("baseline", 0, "old", P2B / "results/shared/baseline/it0000/rating__sm11_old__test/raw.jsonl"),
             ("baseline", 0, "new", P2A / "results/s1/baseline/it0000/rating__sm11__test/raw.jsonl")]
    for cond in CONDITIONS:
        for it in (200, 1500):
            pairs.append(("s1", cond, it, "old",
                          P2B / "results/s1" / cond / f"it{it:04d}" / "rating__sm11_old__test" / "raw.jsonl"))
            pairs.append(("s1", cond, it, "new",
                          P2A / "results/s1" / cond / f"it{it:04d}" / "rating__sm11__test" / "raw.jsonl"))
            for seed in NEW_SEEDS:
                pairs.append((seed, cond, it, "old",
                              P2B / "results" / seed / cond / f"it{it:04d}" / "rating__sm11_old__test" / "raw.jsonl"))
                pairs.append((seed, cond, it, "new",
                              P2B / "results" / seed / cond / f"it{it:04d}" / "rating__sm11__test" / "raw.jsonl"))
    # The tuples above are irregular for baseline. Normalize.
    norm = []
    for item in pairs:
        if item[0] == "baseline":
            _, it, prompt, path = item
            norm.append(("shared", "baseline", it, prompt, path))
        else:
            norm.append(item)
    for seed, model, it, prompt, path in norm:
        _, summary, _ = score_raw(path)
        for _, r in summary.iterrows():
            rows.append({"seed": seed, "model": model, "iteration": it, "prompt": prompt, **r.to_dict()})
    return pd.DataFrame(rows)


def sensitivity(frames, out):
    rows_metrics = []
    for crit in CRITERIA:
        for dataset in ("all_valid", "common_conditions"):
            m = seed_metric_table(frames, 1500, crit, dataset)
            rows_metrics.append(m)
            diffs = contrast_frame(m, ALL_SEEDS, 1500, crit, dataset)
            diffs.to_csv(out / f"sensitivity_differences_{crit}_{dataset}.csv", index=False)
            for family, seeds in (("confirmatory_s2_s5", NEW_SEEDS), ("all_s1_s5", ALL_SEEDS)):
                summary = write_family(diffs, seeds, f"sensitivity_{family}_{crit}_{dataset}", out)
                summary.to_csv(out / f"sensitivity_tests_{family}_{crit}_{dataset}.csv", index=False)
    # Pairwise-common trials: the difference is recomputed on the intersection, not from separate means.
    pair_rows = []
    for crit in CRITERIA:
        for a, b in PRIMARY:
            part = pairwise_values(frames, 1500, crit, a, b)
            part["criterion"] = crit
            part["contrast"] = f"{a} - {b}"
            pair_rows.append(part)
            for family, seeds in (("confirmatory_s2_s5", NEW_SEEDS), ("all_s1_s5", ALL_SEEDS)):
                sub = part[part.seed.isin(seeds)].rename(columns={"diff": "diff"})
                # write_family expects A, B, diff, seed, missing
                sub = sub.assign(A=a, B=b)
                write_family(sub, seeds, f"sensitivity_{family}_{crit}_pairwise_{a}_{b}", out)
    pd.concat(pair_rows, ignore_index=True).to_csv(out / "sensitivity_pairwise_differences.csv", index=False)
    pd.concat(rows_metrics, ignore_index=True).to_csv(out / "sensitivity_metrics.csv", index=False)


def main():
    out = P2B / "analysis" / "experimental"
    out.mkdir(parents=True, exist_ok=True)
    frames = build_trials()
    validity_table(frames).to_csv(out / "wat_validity.csv", index=False)
    curves = curve_table(frames)
    curves.to_csv(out / "wat_learning_curves.csv", index=False)
    secondary_wat(frames, out)

    metrics = seed_metric_table(frames, 1500, "relaxed", "all_valid")
    metrics.to_csv(out / "primary_metrics_it1500.csv", index=False)
    diffs = contrast_frame(metrics, ALL_SEEDS, 1500, "relaxed", "all_valid")
    diffs.to_csv(out / "primary_differences.csv", index=False)
    conf = write_family(diffs, NEW_SEEDS, "confirmatory_s2_s5", out)
    full = write_family(diffs, ALL_SEEDS, "all_s1_s5", out)
    sensitivity(frames, out)

    for seed in NEW_SEEDS:
        run_rating(seed)
        run_if(seed, P2B / "results")
    # Baseline IF is shared and already scored in Phase 2A; rescoring the saved baseline is analysis only.
    run_if("s1", P2A / "results")

    ratings = score_old_and_new()
    ratings.to_csv(out / "rating_old_new_sm11_test.csv", index=False)

    low = validity_table(frames)
    low = low[(low.criterion == "relaxed") & (low.iteration == 1500) & (low.model != "baseline")]
    dumpj({
        "status": "complete",
        "primary_criterion": "relaxed",
        "primary_iteration": 1500,
        "primary_dataset": "all_valid",
        "confirmatory_seeds": NEW_SEEDS,
        "min_relaxed_valid_it1500": int(low.n_valid.min()),
        "holm_confirmatory": bool(conf.holm_applied.all()),
        "holm_all_seeds": bool(full.holm_applied.all()),
        "note": "Saved outputs only. No new training or inference.",
    }, out / "experimental_meta.json")
    print(conf[["contrast", "n", "mean", "sd", "ci_low", "ci_high", "p", "holm_p", "dz",
                "n_positive", "n_negative"]].to_string(index=False))
    print("all seeds")
    print(full[["contrast", "n", "mean", "sd", "ci_low", "ci_high", "p", "holm_p", "dz",
                "n_positive", "n_negative"]].to_string(index=False))


if __name__ == "__main__":
    main()
