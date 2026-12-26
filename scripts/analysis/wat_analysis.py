"""WAT analysis for Phase 2A (criteria and statistics fixed in docs/analysis_plan.md).

  python phase2a/scripts/wat_analysis.py [--seed-id s1] [--results-root ...] [--out ...]

Outputs (phase2a/analysis/<seed>/wat/):
  trials.csv           one row per model x iteration x trial: three validity criteria, coordinates (relaxed and
                       normal parse), flags
  validity.csv         validity rates (+ exclusion reasons) per model x iteration x criterion
  descriptives.csv     per word/axis mean, SD, 95% CI, range; distance from origin
  metrics.csv          key WAT metrics per model x iteration x criterion x dataset (all_valid / common_all)
  comparisons.csv      condition contrasts per checkpoint (Welch on all valid; paired on pairwise-common trials;
                       bootstrap CIs). Exploratory: one trained model per condition, trials are samples from it.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from p2a_common import CONDITIONS, P2A, ROOT

sys.path.insert(0, str(ROOT / "scripts"))
from analyze_wat import classify  # noqa: E402  (pilot betweenness categories)

WORDS = ["Joy", "Surprise", "Sadness"]
NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
LO, HI = -10.0, 10.0
CRITERIA = ["relaxed", "normal", "strict"]
PRIMARY = [("sm_reduced", "shuffled_reduced"), ("sm_reduced", "control_a"), ("sm_reduced", "control_b"),
           ("sm_full", "shuffled_full")]
AUX = [("sm_full", "sm_reduced"), ("shuffled_full", "shuffled_reduced"), ("control_a", "control_b")] + \
      [(c, "baseline") for c in CONDITIONS]
METRICS = {"JoySad_y": ("Joy", "Sadness", "y"), "JoySur_y": ("Joy", "Surprise", "y"),
           "SurSad_y": ("Surprise", "Sadness", "y"), "JoySad_x": ("Joy", "Sadness", "x")}
N_BOOT = 10000


def relaxed_parse(text):
    """Identical rule to scripts/wat_reanalysis.py (pilot)."""
    out = {}
    for w in WORDS:
        pat = re.compile(rf"(?<![A-Za-z]){w}\s*:\s*\(\s*({NUM})\s*,\s*({NUM})\s*\)", re.I)
        occ = [(float(m.group(1)), float(m.group(2))) for m in pat.finditer(text)]
        distinct = sorted(set(occ))
        if not occ:
            out[w] = ("missing", None, 0)
        elif len(distinct) > 1:
            out[w] = ("conflicting", None, len(occ))
        else:
            x, y = distinct[0]
            ok = LO <= x <= HI and LO <= y <= HI
            out[w] = ("ok" if ok else "out_of_range", (x, y) if ok else None, len(occ))
    return out


def load_trials(root):
    rows = []
    for f in sorted(root.glob("*/it*/wat/raw.jsonl")):
        model, it = f.parts[-4], int(f.parts[-3][2:])
        recs = {r["key"]: r for r in map(json.loads, open(f))}
        for t, r in sorted(recs.items()):
            rp = relaxed_parse(r["response"])
            normal = (not r["word_issues"]) and (not r["truncated"])
            row = {"model": model, "iteration": it, "trial": t, "order": "|".join(r["order"]), "seed": r["seed"],
                   "truncated": r["truncated"], "strict_format": r["strict_format"],
                   "generation_tokens": r["generation_tokens"], "wall_seconds": r["wall_seconds"],
                   "valid_normal": normal, "valid_strict": normal and r["strict_format"],
                   "valid_relaxed": all(rp[w][0] == "ok" for w in WORDS),
                   "n_missing": sum(rp[w][0] == "missing" for w in WORDS),
                   "n_conflicting": sum(rp[w][0] == "conflicting" for w in WORDS),
                   "n_out_of_range": sum(rp[w][0] == "out_of_range" for w in WORDS),
                   "identical_repeats": any(rp[w][0] == "ok" and rp[w][2] > 1 for w in WORDS),
                   "response": r["response"]}
            for w in WORDS:
                xy = rp[w][1]
                row[f"{w}_x"], row[f"{w}_y"] = xy if xy else (np.nan, np.nan)
                c = r["coordinates"][w]
                row[f"norm_{w}_x"], row[f"norm_{w}_y"] = (c[0], c[1]) if c else (np.nan, np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def coords(d, crit):
    """Coordinates under a criterion: relaxed parse for relaxed; pilot parser for normal / strict."""
    v = d[d[f"valid_{crit}"]].copy()
    if crit != "relaxed":
        for w in WORDS:
            for ax in "xy":
                v[f"{w}_{ax}"] = v[f"norm_{w}_{ax}"]
    return v


def ci(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return (x.mean() - h, x.mean() + h)


def metric_values(v, m):
    if m == "between_y":
        return np.array([classify(s, j, a) == "strictly_between"
                         for s, j, a in zip(v.Surprise_y, v.Joy_y, v.Sadness_y)], float)
    if m == "between_incl_y":
        return np.array([classify(s, j, a) in ("strictly_between", "on_boundary")
                         for s, j, a in zip(v.Surprise_y, v.Joy_y, v.Sadness_y)], float)
    p, q, ax = METRICS[m]
    return (v[f"{p}_{ax}"] - v[f"{q}_{ax}"]).to_numpy(float)


ALL_METRICS = list(METRICS) + ["between_y", "between_incl_y"]


def boot_ci(a, b=None, paired=False, rng=None):
    a = np.asarray(a, float)
    if b is None:
        idx = rng.integers(0, len(a), (N_BOOT, len(a)))
        s = a[idx].mean(1)
    elif paired:
        d = a - np.asarray(b, float)
        idx = rng.integers(0, len(d), (N_BOOT, len(d)))
        s = d[idx].mean(1)
    else:
        b = np.asarray(b, float)
        s = a[rng.integers(0, len(a), (N_BOOT, len(a)))].mean(1) - b[rng.integers(0, len(b), (N_BOOT, len(b)))].mean(1)
    return tuple(np.percentile(s, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-id", default="s1")
    ap.add_argument("--results-root", default=str(P2A / "results"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or P2A / f"analysis/{a.seed_id}/wat")
    out.mkdir(parents=True, exist_ok=True)
    T = load_trials(Path(a.results_root) / a.seed_id)
    T.drop(columns=["response"]).to_csv(out / "trials.csv", index=False)
    T[["model", "iteration", "trial", "response"]].to_json(out / "responses.jsonl", orient="records", lines=True)
    rng = np.random.default_rng(20261218)

    val, desc, met = [], [], []
    for (model, it), d in T.groupby(["model", "iteration"]):
        for crit in CRITERIA:
            v = coords(d, crit)
            val.append({"model": model, "iteration": it, "criterion": crit, "n_trials": len(d), "n_valid": len(v),
                        "valid_rate": len(v) / len(d), "n_truncated": int(d.truncated.sum()),
                        "n_strict_format": int(d.strict_format.sum()),
                        "n_excl_missing": int((~d.valid_relaxed & (d.n_missing > 0)).sum()),
                        "n_excl_conflicting": int((~d.valid_relaxed & (d.n_conflicting > 0)).sum()),
                        "n_excl_out_of_range": int((~d.valid_relaxed & (d.n_out_of_range > 0)).sum()),
                        "n_identical_repeats_in_valid": int((d.valid_relaxed & d.identical_repeats).sum()),
                        "mean_generation_tokens": d.generation_tokens.mean()})
            for w in WORDS:
                for ax in "xy":
                    s = v[f"{w}_{ax}"].astype(float)
                    lo, hi = ci(s)
                    desc.append({"model": model, "iteration": it, "criterion": crit, "word": w, "axis": ax,
                                 "n": len(s), "mean": s.mean(), "sd": s.std(ddof=1), "ci_low": lo, "ci_high": hi,
                                 "min": s.min(), "max": s.max(), "median": s.median(), "n_unique": s.nunique()})
                dist = np.hypot(v[f"{w}_x"].astype(float), v[f"{w}_y"].astype(float))
                desc.append({"model": model, "iteration": it, "criterion": crit, "word": w, "axis": "dist_origin",
                             "n": len(dist), "mean": dist.mean(), "sd": dist.std(ddof=1),
                             "ci_low": ci(dist)[0], "ci_high": ci(dist)[1], "min": dist.min(), "max": dist.max(),
                             "median": dist.median(), "n_unique": dist.nunique()})

    # common-valid sets
    common = {}
    for crit in CRITERIA:
        base = set(T[(T.model == "baseline") & T[f"valid_{crit}"]].trial)
        for it in sorted(set(T.iteration) - {0}):
            s = set(base)
            for c in CONDITIONS:
                s &= set(T[(T.model == c) & (T.iteration == it) & T[f"valid_{crit}"]].trial)
            common[(crit, it)] = s

    def get(model, it, crit):
        if model == "baseline":
            it = 0
        return coords(T[(T.model == model) & (T.iteration == it)], crit)

    for (model, it), d in T.groupby(["model", "iteration"]):
        for crit in CRITERIA:
            v = coords(d, crit)
            sets = {"all_valid": v}
            its_ = [it] if it else sorted(set(T.iteration) - {0})
            if model == "baseline":
                for i2 in its_:
                    sets[f"common_all@it{i2}"] = v[v.trial.isin(common.get((crit, i2), set()))]
            else:
                sets["common_all"] = v[v.trial.isin(common.get((crit, it), set()))]
            for dsname, vv in sets.items():
                row = {"model": model, "iteration": it, "criterion": crit, "dataset": dsname, "n": len(vv)}
                for m in ALL_METRICS:
                    x = metric_values(vv, m) if len(vv) else np.array([])
                    row[f"{m}_mean"] = x.mean() if len(x) else np.nan
                    row[f"{m}_sd"] = x.std(ddof=1) if len(x) > 1 else np.nan
                    lo, hi = ci(x) if m in METRICS else (np.nan, np.nan)
                    if m not in METRICS and len(x):
                        lo, hi = boot_ci(x, rng=rng)
                    row[f"{m}_ci_low"], row[f"{m}_ci_high"] = lo, hi
                met.append(row)

    comp = []
    its = sorted(set(T.iteration) - {0})
    for kind, pairs in (("primary", PRIMARY), ("auxiliary", AUX)):
        for A, B in pairs:
            for it in its:
                for crit in CRITERIA:
                    va, vb = get(A, it, crit), get(B, it, crit)
                    if not len(va) or not len(vb):
                        continue
                    pc = sorted(set(va.trial) & set(vb.trial))
                    pa, pb = va.set_index("trial").loc[pc].reset_index(), vb.set_index("trial").loc[pc].reset_index()
                    for m in ALL_METRICS:
                        xa, xb = metric_values(va, m), metric_values(vb, m)
                        diff = xa.mean() - xb.mean()
                        w = stats.ttest_ind(xa, xb, equal_var=False) if len(xa) > 1 and len(xb) > 1 else None
                        sa, sb = xa.var(ddof=1) / len(xa), xb.var(ddof=1) / len(xb)
                        dfw = (sa + sb) ** 2 / (sa ** 2 / (len(xa) - 1) + sb ** 2 / (len(xb) - 1)) if sa + sb > 0 else np.nan
                        h = stats.t.ppf(.975, dfw) * np.sqrt(sa + sb) if sa + sb > 0 else np.nan
                        ya, yb = metric_values(pa, m), metric_values(pb, m)
                        dd = ya - yb
                        hp = stats.t.ppf(.975, len(dd) - 1) * dd.std(ddof=1) / np.sqrt(len(dd)) if len(dd) > 1 else np.nan
                        bl, bh = boot_ci(xa, xb, rng=rng)
                        pbl, pbh = boot_ci(ya, yb, paired=True, rng=rng) if len(dd) > 1 else (np.nan, np.nan)
                        comp.append({"kind": kind, "A": A, "B": B, "iteration": it, "criterion": crit, "metric": m,
                                     "n_A": len(xa), "n_B": len(xb), "mean_A": xa.mean(), "mean_B": xb.mean(),
                                     "diff_all_valid": diff, "welch_ci_low": diff - h, "welch_ci_high": diff + h,
                                     "welch_p": w.pvalue if w is not None else np.nan,
                                     "boot_ci_low": bl, "boot_ci_high": bh,
                                     "n_paired": len(dd), "diff_paired": dd.mean() if len(dd) else np.nan,
                                     "paired_ci_low": dd.mean() - hp if len(dd) > 1 else np.nan,
                                     "paired_ci_high": dd.mean() + hp if len(dd) > 1 else np.nan,
                                     "paired_boot_ci_low": pbl, "paired_boot_ci_high": pbh,
                                     "hedges_g_all_valid": diff / np.sqrt((xa.var(ddof=1) + xb.var(ddof=1)) / 2)
                                     if (xa.var(ddof=1) + xb.var(ddof=1)) > 0 else np.nan})
    pd.DataFrame(val).to_csv(out / "validity.csv", index=False)
    pd.DataFrame(desc).to_csv(out / "descriptives.csv", index=False)
    M = pd.DataFrame(met)
    M.to_csv(out / "metrics.csv", index=False)
    C = pd.DataFrame(comp)
    C.to_csv(out / "comparisons.csv", index=False)
    json.dump({"common_all_sizes": {f"{k[0]}@it{k[1]}": len(v) for k, v in common.items()},
               "note": "Exploratory description of single trained models (one training seed). Trial-level CIs "
                       "and p-values describe sampling variability of each model's outputs, not training-run "
                       "reproducibility."}, open(out / "analysis_meta.json", "w"), indent=2)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(val).query("criterion == 'relaxed'").round(3).to_string())
    print(M.query("criterion == 'relaxed' and dataset == 'all_valid'")[
        ["model", "iteration", "n", "JoySad_y_mean", "JoySur_y_mean", "SurSad_y_mean", "between_y_mean",
         "JoySad_x_mean"]].round(2).to_string())


if __name__ == "__main__":
    main()
