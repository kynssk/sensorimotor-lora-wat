"""OI-12: check the saved WAT distance metrics against trial-level coordinates (descriptive only).

For every seed x model x iteration x criterion, recompute from the saved WAT trials.csv files:
  euclid_JoySur_mean, euclid_SurSad_mean, euclid_JoySad_mean (wat_pairwise.csv) and
  mean_pairwise_euclid (wat_spatial.csv; mean over trials of the mean of the three pair distances).
Relaxed uses the relaxed coordinates; Normal/Strict use the norm_* coordinates (phase2a/scripts/wat_analysis.py).
No statistical tests. Outputs go to manuscript_supplement/analysis/oi12_distances/.
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "phase2b/analysis/experimental"
OUT = ROOT / "manuscript_supplement" / "analysis" / "oi12_distances"
TRIALS = {s: ROOT / f"phase2b/analysis/{s}/wat/trials.csv" for s in ("s2", "s3", "s4", "s5")}
TRIALS["s1"] = ROOT / "phase2a/analysis/s1/wat/trials.csv"
WORDS = ["Joy", "Surprise", "Sadness"]
PAIRS = {"JoySur": ("Joy", "Surprise"), "SurSad": ("Surprise", "Sadness"), "JoySad": ("Joy", "Sadness")}
TOL = 1e-9


def coords(t, crit):
    v = t[t[f"valid_{crit}"].astype(bool)]
    pre = "" if crit == "relaxed" else "norm_"
    return {w: v[[f"{pre}{w}_x", f"{pre}{w}_y"]].astype(float).to_numpy() for w in WORDS}, len(v)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pw = pd.read_csv(EXP / "wat_pairwise.csv")
    spt = pd.read_csv(EXP / "wat_spatial.csv")
    rows = []
    for seed, path in TRIALS.items():
        t = pd.read_csv(path)
        for (model, it), d in t.groupby(["model", "iteration"]):
            for crit in ("relaxed", "normal", "strict"):
                c, n = coords(d, crit)
                if n == 0:
                    continue
                dist = {k: np.linalg.norm(c[a] - c[b], axis=1) for k, (a, b) in PAIRS.items()}
                rec = {f"euclid_{k}_mean": float(v.mean()) for k, v in dist.items()}
                rec["mean_pairwise_euclid"] = float(np.mean([np.mean([dist[k][i] for k in PAIRS]) for i in range(n)]))
                key = dict(seed=seed, model=model, iteration=int(it), criterion=crit)
                prow = pw[(pw.seed == seed) & (pw.model == model) & (pw.iteration == it) & (pw.criterion == crit)]
                srow = spt[(spt.seed == seed) & (spt.model == model) & (spt.iteration == it) & (spt.criterion == crit)]
                for col, rv in rec.items():
                    src = srow if col == "mean_pairwise_euclid" else prow
                    if len(src) != 1:
                        rows.append({**key, "metric": col, "n_valid": n, "table_value": np.nan,
                                     "recomputed": rv, "abs_diff": np.nan, "match": False,
                                     "note": f"{len(src)} rows in saved table"})
                        continue
                    tv = float(src.iloc[0][col])
                    rows.append({**key, "metric": col, "n_valid": n, "table_value": tv, "recomputed": rv,
                                 "abs_diff": abs(tv - rv), "match": abs(tv - rv) <= TOL, "note": ""})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "oi12_distance_recompute_check.csv", index=False, float_format="%.12f")
    summ = out.groupby(["metric", "criterion"]).agg(n_cells=("match", "size"), n_match=("match", "sum"),
                                                    max_abs_diff=("abs_diff", "max")).reset_index()
    summ.to_csv(OUT / "oi12_summary.csv", index=False)
    print(summ.to_string(index=False))
    print(f"total {int(out.match.sum())}/{len(out)}")


if __name__ == "__main__":
    main()
