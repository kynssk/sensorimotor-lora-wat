"""Seed-level Phase 2B analysis.

Experimental outputs go to phase2b/analysis/experimental and stay incomplete until
s2–s5 exist. Fixture outputs go to phase2b/analysis/_fixture and are not results.
The Phase 2A s1 reproduction check goes to phase2b/analysis/code_check_s1.

  python phase2b/scripts/analyze_multiseed.py --self-test
  python phase2b/scripts/analyze_multiseed.py --code-check-s1
  python phase2b/scripts/analyze_multiseed.py --fixture
  python phase2b/scripts/analyze_multiseed.py --experimental
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from p2b_common import (ALL_SEEDS, CONDITIONS, NEW_SEEDS, P2A, P2A2, P2B, PRIMARY, ROOT, SM4, SM7, dumpj)
from seed_stats import family_table, holm, paired_summary

sys.path.insert(0, str(P2A / "scripts"))
from wat_analysis import coords  # noqa: E402

PRIMARY_METRIC = "JoySad_y"
PRIMARY_IT = 1500
PRIMARY_CRIT = "relaxed"


def joysad_mean(frame, crit):
    v = coords(frame, crit)
    if not len(v):
        return np.nan, 0
    return float((v.Joy_y.astype(float) - v.Sadness_y.astype(float)).mean()), int(len(v))


def seed_metric_table(trials_by_seed, iteration, criterion, dataset):
    """dataset: all_valid | common_conditions | pairwise is applied later."""
    rows = []
    for seed, T in trials_by_seed.items():
        if T is None or not len(T):
            for model in ["baseline"] + CONDITIONS:
                rows.append({"seed": seed, "model": model, "iteration": iteration, "criterion": criterion,
                             "dataset": dataset, "value": np.nan, "n_trials": 0, "missing": True})
            continue
        present = {}
        for model in ["baseline"] + CONDITIONS:
            it = 0 if model == "baseline" else iteration
            d = T[(T.model == model) & (T.iteration == it)]
            if dataset == "common_conditions" and model != "baseline":
                ids = common_trial_ids(T, iteration, criterion)
                d = d[d.trial.isin(ids)] if len(d) else d
            val, n = joysad_mean(d, criterion) if len(d) else (np.nan, 0)
            present[model] = (val, n)
            rows.append({"seed": seed, "model": model, "iteration": iteration, "criterion": criterion,
                         "dataset": dataset, "value": val, "n_trials": n,
                         "missing": not np.isfinite(val)})
    return pd.DataFrame(rows)


def common_trial_ids(T, iteration, criterion):
    ids = None
    for model in CONDITIONS:
        d = T[(T.model == model) & (T.iteration == iteration)]
        v = coords(d, criterion) if len(d) else d
        s = set(v.trial.tolist()) if len(v) else set()
        ids = s if ids is None else (ids & s)
    return ids or set()


def pairwise_values(trials_by_seed, iteration, criterion, a, b):
    rows = []
    for seed, T in trials_by_seed.items():
        if T is None or not len(T):
            rows.append({"seed": seed, "A": a, "B": b, "diff": np.nan, "n_trials": 0, "missing": True,
                         "reason": "seed has no trials"})
            continue
        da = T[(T.model == a) & (T.iteration == iteration)]
        db = T[(T.model == b) & (T.iteration == iteration)]
        va, vb = coords(da, criterion) if len(da) else da, coords(db, criterion) if len(db) else db
        if not len(va) or not len(vb):
            rows.append({"seed": seed, "A": a, "B": b, "diff": np.nan, "n_trials": 0, "missing": True,
                         "reason": "one or both conditions have no valid trials"})
            continue
        ids = set(va.trial) & set(vb.trial)
        if not ids:
            rows.append({"seed": seed, "A": a, "B": b, "diff": np.nan, "n_trials": 0, "missing": True,
                         "reason": "no paired valid trials"})
            continue
        xa = va.set_index("trial").loc[sorted(ids)]
        xb = vb.set_index("trial").loc[sorted(ids)]
        diff = float((xa.Joy_y - xa.Sadness_y).mean() - (xb.Joy_y - xb.Sadness_y).mean())
        rows.append({"seed": seed, "A": a, "B": b, "diff": diff, "n_trials": len(ids), "missing": False,
                     "reason": ""})
    return pd.DataFrame(rows)


def contrast_frame(metrics, seeds, iteration, criterion, dataset):
    """Seed-level A−B on already aggregated all_valid or common_conditions means."""
    rows = []
    sub = metrics[(metrics.iteration == iteration) & (metrics.criterion == criterion) & (metrics.dataset == dataset)]
    for a, b in PRIMARY:
        for seed in seeds:
            ra = sub[(sub.seed == seed) & (sub.model == a)]
            rb = sub[(sub.seed == seed) & (sub.model == b)]
            if not len(ra) or not len(rb) or ra.missing.iloc[0] or rb.missing.iloc[0]:
                rows.append({"seed": seed, "A": a, "B": b, "contrast": f"{a} - {b}", "diff": np.nan,
                             "n_A": int(ra.n_trials.iloc[0]) if len(ra) else 0,
                             "n_B": int(rb.n_trials.iloc[0]) if len(rb) else 0, "missing": True})
            else:
                rows.append({"seed": seed, "A": a, "B": b, "contrast": f"{a} - {b}",
                             "diff": float(ra.value.iloc[0] - rb.value.iloc[0]),
                             "n_A": int(ra.n_trials.iloc[0]), "n_B": int(rb.n_trials.iloc[0]), "missing": False})
    return pd.DataFrame(rows)


def summarize_contrasts(diffs, family_name):
    rows = []
    summaries = []
    for a, b in PRIMARY:
        label = f"{a} - {b}"
        part = diffs[(diffs.A == a) & (diffs.B == b)]
        finite = part[np.isfinite(part["diff"].to_numpy(float))]
        stat = paired_summary(finite["diff"].to_numpy(float))
        stat.update({"family": family_name, "contrast": label, "A": a, "B": b,
                     "seeds_used": finite.seed.tolist(),
                     "seeds_missing": part.loc[~np.isfinite(part["diff"].to_numpy(float)), "seed"].tolist()})
        summaries.append(stat)
    table = family_table(summaries)
    for item in table:
        rows.append(item)
    return pd.DataFrame(rows)


def write_family(diffs, seeds, family_name, out):
    sub = diffs[diffs.seed.isin(seeds)].copy()
    # Drop seeds that are entirely absent from the input rather than inventing them.
    summary = summarize_contrasts(sub, family_name)
    sub.to_csv(out / f"differences_{family_name}.csv", index=False)
    summary.to_csv(out / f"tests_{family_name}.csv", index=False)
    return summary


def make_fixture_trials():
    """Synthetic coordinates. Not experimental results.

    s3 has no shuffled_full rows, so that contrast is missing one seed.
    Means are constant across the 10 trials of a cell, so the cell mean is exact.
    """
    plan = {
        "s1": {"sm_reduced": 4.0, "shuffled_reduced": 2.0, "control_a": 1.0, "control_b": 3.5,
               "sm_full": 5.0, "shuffled_full": 1.5},
        "s2": {"sm_reduced": 3.6, "shuffled_reduced": 2.4, "control_a": 1.4, "control_b": 3.1,
               "sm_full": 4.6, "shuffled_full": 2.1},
        "s3": {"sm_reduced": 3.2, "shuffled_reduced": 2.1, "control_a": 0.7, "control_b": 2.8,
               "sm_full": 4.2},  # shuffled_full omitted on purpose
        "s4": {"sm_reduced": 4.4, "shuffled_reduced": 2.6, "control_a": 1.6, "control_b": 3.8,
               "sm_full": 5.2, "shuffled_full": 1.8},
        "s5": {"sm_reduced": 3.8, "shuffled_reduced": 1.9, "control_a": 1.1, "control_b": 3.3,
               "sm_full": 4.8, "shuffled_full": 2.4},
    }
    frames = {}
    for seed, conds in plan.items():
        rows = []
        for model, mean in conds.items():
            for it in (200, 1500):
                # A second checkpoint shifts every condition by the same amount so contrasts are stable.
                shift = 0.0 if it == 1500 else -0.5
                for trial in range(10):
                    yj = mean + shift
                    rows.append({"model": model, "iteration": it, "trial": trial,
                                 "valid_relaxed": True, "valid_normal": True, "valid_strict": trial % 5 != 0,
                                 "Joy_x": 1.0, "Joy_y": yj, "Surprise_x": 0.0, "Surprise_y": yj / 2,
                                 "Sadness_x": -1.0, "Sadness_y": 0.0,
                                 "norm_Joy_x": 1.0, "norm_Joy_y": yj, "norm_Surprise_x": 0.0,
                                 "norm_Surprise_y": yj / 2, "norm_Sadness_x": -1.0, "norm_Sadness_y": 0.0})
        frames[seed] = pd.DataFrame(rows)
    return frames, plan


def self_test():
    # Holm hand calculation: sorted p = 0.01, 0.03, 0.04, 0.20.
    raw = [0.04, 0.01, 0.20, 0.03]
    got = holm(raw)
    expect = [0.09, 0.04, 0.20, 0.09]
    if not np.allclose(got, expect):
        raise SystemExit(f"Holm {got} != {expect}")
    diff = np.array([1.0, 2.0, 3.0, 4.0])
    s = paired_summary(diff)
    from scipy import stats
    ref = stats.ttest_1samp(diff, 0.0)
    if s["n"] != 4 or not np.isclose(s["mean"], 2.5) or not np.isclose(s["p"], ref.pvalue):
        raise SystemExit(f"paired summary mismatch {s}")
    if not np.isclose(s["dz"], 2.5 / diff.std(ddof=1)):
        raise SystemExit("Cohen dz mismatch")
    if not (s["ci_low"] < s["mean"] < s["ci_high"]):
        raise SystemExit("CI does not cover the mean")
    # n=1 and sd=0 stay undefined. They are not filled in.
    if paired_summary([1.0])["undefined_reason"] != "fewer than 2 seeds":
        raise SystemExit("n=1 should be undefined")
    if paired_summary([2.0, 2.0])["undefined_reason"] != "sample sd is 0":
        raise SystemExit("zero sd should be undefined")
    incomplete = family_table([paired_summary([1, 2, 3]), {"p": np.nan, "n": 1}])
    if any(r["holm_applied"] for r in incomplete):
        raise SystemExit("Holm must not run when a family member is undefined")
    print("self-test passed", {"holm": got, "t": s["t"], "dz": s["dz"], "p": s["p"],
                                "ci": [s["ci_low"], s["ci_high"]]})


def code_check_s1(out=None):
    out = Path(out or P2B / "analysis/code_check_s1")
    out.mkdir(parents=True, exist_ok=True)
    T = pd.read_csv(P2A / "analysis/s1/wat/trials.csv")
    M = pd.read_csv(P2A / "analysis/s1/wat/metrics.csv")
    checks = []
    for model in ["baseline"] + CONDITIONS:
        it = 0 if model == "baseline" else 1500
        got, n = joysad_mean(T[(T.model == model) & (T.iteration == it)], "relaxed")
        exp = M[(M.model == model) & (M.iteration == it) & (M.criterion == "relaxed")
                & (M.dataset == "all_valid")].JoySad_y_mean.iloc[0]
        checks.append({"model": model, "iteration": it, "recomputed": got, "phase2a_metrics": float(exp),
                       "n_trials": n, "abs_diff": abs(got - float(exp))})
        if abs(got - float(exp)) > 1e-8:
            raise SystemExit(f"s1 {model} JoySad_y {got} != phase2a {exp}")
    pd.DataFrame(checks).to_csv(out / "joysad_matches_phase2a.csv", index=False)
    # Single seed: the t-test is undefined. Do not borrow trials as replicates.
    metrics = seed_metric_table({"s1": T}, 1500, "relaxed", "all_valid")
    diffs = contrast_frame(metrics, ["s1"], 1500, "relaxed", "all_valid")
    summary = write_family(diffs, ["s1"], "all5_partial_s1_only", out)
    if summary.holm_applied.any() or (summary.n != 1).any():
        raise SystemExit("s1-only family should have n=1 and no Holm adjustment")
    # Secondary functions from Phase 2A.2, on the real s1 trials only.
    sys.path.insert(0, str(P2A2 / "scripts"))
    from analyze_wat_detail import pairwise, pattern_decomposition, relative_positions, spatial_spread
    pair = pairwise(T)
    rel_trials, rel = relative_positions(T)
    spat = spatial_spread(T)
    patt = pattern_decomposition(T)
    pair.to_csv(out / "pairwise_s1.csv", index=False)
    rel.to_csv(out / "surprise_relative_s1.csv", index=False)
    spat.to_csv(out / "spatial_s1.csv", index=False)
    patt.to_csv(out / "pattern_s1.csv", index=False)
    # Keep the trial-level R_y file, but it is large; store only it1500 relaxed threshold 0.01.
    keep = rel_trials[(rel_trials.iteration.isin([0, 1500])) & (rel_trials.criterion == "relaxed")
                      & (rel_trials.threshold == 0.01)]
    keep.to_csv(out / "relative_trials_s1_it1500_thr0.01.csv", index=False)
    dumpj({"status": "code check of existing s1; not a multi-seed result",
           "joysad_max_abs_diff_vs_phase2a": float(max(c["abs_diff"] for c in checks)),
           "t_test": "undefined at n=1", "missing_seeds": NEW_SEEDS}, out / "code_check_meta.json")
    print(pd.DataFrame(checks).round(6).to_string(index=False))
    print("s1 code check passed; t-test correctly undefined")
    return out


def run_fixture(out=None):
    out = Path(out or P2B / "analysis/_fixture")
    out.mkdir(parents=True, exist_ok=True)
    (out / "NOT_EXPERIMENTAL_RESULTS.txt").write_text(
        "Synthetic coordinates for testing the aggregation code. Do not report as Phase 2B results.\n")
    frames, plan = make_fixture_trials()
    metrics = seed_metric_table(frames, 1500, "relaxed", "all_valid")
    metrics.to_csv(out / "metrics_all_valid_relaxed_it1500.csv", index=False)
    diffs = contrast_frame(metrics, ALL_SEEDS, 1500, "relaxed", "all_valid")
    conf = write_family(diffs, NEW_SEEDS, "confirmatory_s2_s5", out)
    full = write_family(diffs, ALL_SEEDS, "all_s1_s5", out)
    # Designed s3 shuffled_full absence.
    missing = diffs[(diffs.seed == "s3") & (diffs.B == "shuffled_full")]
    if not missing.missing.all():
        raise SystemExit("fixture failed to mark s3 shuffled_full as missing")
    # Confirmatory family must not include s1, and Holm runs because every contrast still has >=2 seeds.
    if not conf.holm_applied.all():
        raise SystemExit(f"confirmatory Holm should run:\n{conf}")
    if set(conf.family) != {"confirmatory_s2_s5"}:
        raise SystemExit("family label mixed")
    # s1 is only in the all-seed family. Contrast 4 (sm_full - shuffled_full) loses s3 in both.
    c4 = full[full.A.eq("sm_full") & full.B.eq("shuffled_full")].iloc[0]
    if c4.n != 4 or "s3" not in c4.seeds_missing or "s1" not in c4.seeds_used:
        raise SystemExit(f"all-seed contrast 4 accounting wrong: {c4.to_dict()}")
    c4c = conf[conf.A.eq("sm_full") & conf.B.eq("shuffled_full")].iloc[0]
    if c4c.n != 3 or "s1" in c4c.seeds_used:
        raise SystemExit(f"confirmatory contrast 4 should be s2,s4,s5 only: {c4c.to_dict()}")
    # Exact first contrast on confirmatory seeds: sm_reduced - shuffled_reduced.
    designed = []
    for seed in NEW_SEEDS:
        designed.append(plan[seed]["sm_reduced"] - plan[seed]["shuffled_reduced"])
    stat = paired_summary(designed)
    got = conf[(conf.A == "sm_reduced") & (conf.B == "shuffled_reduced")].iloc[0]
    if not np.isclose(got["mean"], stat["mean"]) or not np.isclose(got["dz"], stat["dz"]):
        raise SystemExit(f"fixture contrast mean {got['mean']} != {stat['mean']}")
    # Strict criterion drops every 5th trial but the mean is unchanged because every trial shares the mean.
    strict = seed_metric_table(frames, 1500, "strict", "all_valid")
    if not np.allclose(strict.loc[strict.model == "sm_reduced", "value"].to_numpy(float),
                       metrics.loc[metrics.model == "sm_reduced", "value"].to_numpy(float)):
        raise SystemExit("strict-criterion means should match this constant-within-cell fixture")
    # Learning-curve table at two iterations.
    curve = pd.concat([
        seed_metric_table(frames, 200, "relaxed", "all_valid"),
        metrics,
    ], ignore_index=True)
    curve.to_csv(out / "learning_curve_fixture.csv", index=False)
    dumpj({"status": "fixture", "not_experimental": True, "designed_plan_it1500": plan,
           "confirmatory_contrast1_mean": float(got["mean"]), "confirmatory_contrast1_dz": float(got["dz"]),
           "confirmatory_holm": True, "s3_shuffled_full": "missing, not imputed"}, out / "fixture_meta.json")
    print("fixture passed")
    print(conf[["contrast", "n", "mean", "sd", "p", "holm_p", "dz", "n_positive", "n_negative"]].round(4).to_string(index=False))
    return out


def run_experimental(out=None):
    """Real seeds only. Missing s2–s5 are reported as missing and are not imputed."""
    out = Path(out or P2B / "analysis/experimental")
    out.mkdir(parents=True, exist_ok=True)
    frames = {}
    available = []
    s1 = P2A / "analysis/s1/wat/trials.csv"
    if s1.exists():
        frames["s1"] = pd.read_csv(s1)
        available.append("s1")
    for seed in NEW_SEEDS:
        path = P2B / "results" / seed
        trials = P2B / "analysis" / seed / "wat" / "trials.csv"
        if trials.exists():
            frames[seed] = pd.read_csv(trials)
            available.append(seed)
        else:
            frames[seed] = None
    if len(available) < 2:
        metrics = seed_metric_table({s: frames[s] for s in frames if frames[s] is not None}, 1500, "relaxed", "all_valid")
        metrics.to_csv(out / "metrics_partial.csv", index=False)
        dumpj({"status": "incomplete", "available_seeds": available, "missing_seeds": [s for s in ALL_SEEDS if s not in available],
               "tests": "not computed; fewer than 2 trained seeds are present",
               "note": "s2–s5 main training has not been run. This file is not a Phase 2B result."},
              out / "experimental_meta.json")
        print(f"experimental analysis incomplete; available={available}")
        return out
    metrics = seed_metric_table(frames, 1500, "relaxed", "all_valid")
    diffs = contrast_frame(metrics, [s for s in ALL_SEEDS if frames.get(s) is not None], 1500, "relaxed", "all_valid")
    write_family(diffs, [s for s in NEW_SEEDS if s in available], "confirmatory_s2_s5", out)
    write_family(diffs, [s for s in ALL_SEEDS if s in available], "all_s1_s5", out)
    dumpj({"status": "partial" if len(available) < 5 else "complete", "available_seeds": available},
          out / "experimental_meta.json")
    return out


def score_prompt_agreement():
    """Score the existing full-test baseline under both prompts. No new generation."""
    from score_rating import score_raw
    out = P2B / "analysis/code_check_s1/old_prompt_baseline"
    out.mkdir(parents=True, exist_ok=True)
    old_raw = P2B / "results/shared/baseline/it0000/rating__sm11_old__test/raw.jsonl"
    new_raw = P2A / "results/s1/baseline/it0000/rating__sm11__test/raw.jsonl"
    Po, So, _ = score_raw(old_raw)
    Pn, Sn, _ = score_raw(new_raw)
    So.to_csv(out / "old_prompt_summary.csv", index=False)
    Sn.to_csv(out / "new_prompt_summary.csv", index=False)
    Po.to_csv(out / "old_prompt_per_dim.csv", index=False)
    ref = json.loads((P2A2 / "results/baseline_rating_audit/new_test__old_prompt/summary.json").read_text())
    old_all = So[So.subset == "all11"].iloc[0]
    agree = {
        "old_mae": float(old_all.mae), "phase2a2_mae": ref["mae"], "mae_abs_diff": abs(float(old_all.mae) - ref["mae"]),
        "old_mean_dim_pearson": float(old_all.mean_dim_pearson), "phase2a2_pearson": ref["mean_dim_pearson"],
        "pearson_abs_diff": abs(float(old_all.mean_dim_pearson) - ref["mean_dim_pearson"]),
        "const_correlation": "undefined",
        "note": "Baseline only. Trained-model old-vs-new agreement is not computed until those runs exist.",
    }
    # Phase 2A metrics_summary for the new prompt, baseline, sm11, test, true, own (all trained dims = 11).
    ms = pd.read_csv(P2A / "analysis/s1/rating/metrics_summary.csv")
    row = ms[(ms.model == "baseline") & (ms.iteration == 0) & (ms.prompt == "sm11") & (ms["items"] == "test")
             & (ms.target == "true") & (ms.subset == "own")]
    if len(row) != 1:
        raise SystemExit("could not find the Phase 2A baseline SM11 test row")
    new_all = Sn[Sn.subset == "all11"].iloc[0]
    agree["new_mae"] = float(new_all.mae)
    agree["phase2a_mae"] = float(row.mae.iloc[0])
    agree["new_mae_abs_diff"] = abs(agree["new_mae"] - agree["phase2a_mae"])
    agree["new_pearson_abs_diff"] = abs(float(new_all.mean_dim_pearson) - float(row.mean_dim_pearson.iloc[0]))
    if agree["mae_abs_diff"] > 1e-8 or agree["pearson_abs_diff"] > 1e-8:
        raise SystemExit(f"old-prompt score does not match Phase 2A.2: {agree}")
    if agree["new_mae_abs_diff"] > 1e-8 or agree["new_pearson_abs_diff"] > 1e-8:
        raise SystemExit(f"new-prompt score does not match Phase 2A: {agree}")
    # Direction helper on the two baseline summaries: not a condition contrast.
    agree["baseline_mae_old_minus_new"] = agree["old_mae"] - agree["new_mae"]
    agree["baseline_pearson_old_minus_new"] = float(old_all.mean_dim_pearson) - float(new_all.mean_dim_pearson)
    dumpj(agree, out / "agreement_baseline_only.json")
    print("baseline prompt scores match existing audits", {k: agree[k] for k in
          ("mae_abs_diff", "pearson_abs_diff", "new_mae_abs_diff", "new_pearson_abs_diff")})
    return agree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--code-check-s1", action="store_true")
    ap.add_argument("--fixture", action="store_true")
    ap.add_argument("--experimental", action="store_true")
    ap.add_argument("--score-baseline-prompts", action="store_true")
    a = ap.parse_args()
    if not any(vars(a).values()):
        a.self_test = a.code_check_s1 = a.fixture = a.experimental = a.score_baseline_prompts = True
    if a.self_test:
        self_test()
    if a.code_check_s1:
        code_check_s1()
    if a.fixture:
        run_fixture()
    if a.experimental:
        run_experimental()
    if a.score_baseline_prompts:
        score_prompt_agreement()


if __name__ == "__main__":
    main()
