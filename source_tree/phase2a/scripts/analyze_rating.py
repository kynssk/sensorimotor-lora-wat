"""Rating-task analysis (own-task learning, cross-task transfer to the common 11-d SM prompt, Train-word recall).

  python phase2a/scripts/analyze_rating.py [--seed-id s1] [--results-root ...] [--out ...]

Outputs (phase2a/analysis/<seed>/rating/):
  items_long.csv          one row per model x iteration x prompt x item set x item x dimension (prediction, targets)
  format_summary.csv      format compliance per model x iteration x prompt x item set
  metrics_per_dim.csv     per dimension metrics (true / assigned targets)
  metrics_summary.csv     aggregate metrics per dimension subset (own dims; for sm11 also sel4 / unsel7)
The baseline (iteration 0) rows are stored once with model = baseline.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from p2a_common import CONDITIONS, DATA, P2A, SM4, SM7, SM11, load_cfg

KEY_DIMS = None
DEC2 = re.compile(r"^[-+]?\d+\.\d{2}$")


def key_dims(cfg):
    c = cfg["conditions"]
    return {"sm11": c["sm_full"]["dims"], "sm4": c["sm_reduced"]["dims"], "ctrl_a": c["control_a"]["dims"],
            "ctrl_b": c["control_b"]["dims"]}


def corr(x, y, kind):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(stats.pearsonr(x, y)[0] if kind == "p" else stats.spearmanr(x, y)[0])


def load_tables(seed_id):
    t = {s: pd.read_csv(DATA / f"splits/{s}.csv", keep_default_na=False, na_values=[""]).set_index("word")
         for s in ("train", "valid", "test")}
    t["recall"] = pd.read_csv(DATA / f"eval_items/recall_probe_{seed_id}.csv", keep_default_na=False,
                              na_values=[""]).set_index("word")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-id", default="s1")
    ap.add_argument("--results-root", default=str(P2A / "results"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_cfg()
    KD = key_dims(cfg)
    out = Path(a.out or P2A / f"analysis/{a.seed_id}/rating")
    out.mkdir(parents=True, exist_ok=True)
    tabs = load_tables(a.seed_id)
    train_mean = {d: float(tabs["train"][d].mean()) for k in KD for d in KD[k] if d in tabs["train"].columns}
    rows, fmt = [], []
    root = Path(a.results_root) / a.seed_id
    # Public-candidate copy: keep previously saved control aggregates. Word-level
    # control gold is withheld, so those metrics cannot be recomputed here.
    prev_items = out / "items_long.csv"
    prev_per_dim = out / "metrics_per_dim.csv"
    prev_summary = out / "metrics_summary.csv"
    saved_control_items = pd.read_csv(prev_items) if prev_items.exists() else None
    saved_control_per_dim = pd.read_csv(prev_per_dim) if prev_per_dim.exists() else None
    saved_control_summary = pd.read_csv(prev_summary) if prev_summary.exists() else None
    for f in sorted(root.glob("*/it*/rating__*/raw.jsonl")):
        model, it, task = f.parts[-4], int(f.parts[-3][2:]), f.parts[-2]
        _, key, items = task.split("__")
        dims = KD[key]
        recs = list({r["key"]: r for r in map(json.loads, open(f))}.values())
        tab = tabs[items]
        # Model predictions are retained even when the matching gold columns are withheld.
        gold_available = all(d in tab.columns for d in dims)
        n2 = 0
        for r in recs:
            word = r["key"]
            raw_vals = r["raw_values"]
            all_dec2 = all(len(raw_vals[d]) == 1 and DEC2.match(raw_vals[d][0]) for d in dims)
            n2 += all_dec2
            for d in dims:
                v = r["values"][d]
                row = {"model": model, "iteration": it, "prompt": key, "items": items, "word": word, "dim": d,
                       "pred": v, "true": (float(tab.loc[word, d]) if gold_available else np.nan),
                       "issue": r["dimension_issues"].get(d, ""),
                       "truncated": r["truncated"]}
                if items == "recall" and d in SM11:
                    row["assigned"] = float(tab.loc[word, f"{d}_assigned"])
                rows.append(row)
        fmt.append({"model": model, "iteration": it, "prompt": key, "items": items, "n_items": len(recs),
                    "strict_format_rate": np.mean([r["strict_format"] for r in recs]),
                    "all_dims_valid_rate": np.mean([r["n_valid_dimensions"] == len(dims) and not r["truncated"]
                                                    for r in recs]),
                    "two_decimals_rate": n2 / len(recs), "truncated_rate": np.mean([r["truncated"] for r in recs]),
                    "mean_generation_tokens": np.mean([r["generation_tokens"] for r in recs]),
                    "sec_per_item": np.mean([r["wall_seconds"] for r in recs]),
                    "dim_valid_rate": np.mean([r["n_valid_dimensions"] / len(dims) for r in recs])})
    L = pd.DataFrame(rows)
    L.to_csv(out / "items_long.csv", index=False)
    F = pd.DataFrame(fmt)
    F.to_csv(out / "format_summary.csv", index=False)

    per_dim, summ = [], []
    for (model, it, key, items), g in L.groupby(["model", "iteration", "prompt", "items"]):
        if g["true"].isna().all():
            continue
        targets = ["true"] + (["assigned"] if items == "recall" and key in ("sm11", "sm4") else [])
        for tgt in targets:
            for d, gd in g.groupby("dim"):
                v = gd.dropna(subset=["pred"])
                x, y = v.pred.to_numpy(float), v[tgt].to_numpy(float)
                per_dim.append({"model": model, "iteration": it, "prompt": key, "items": items, "target": tgt,
                                "dim": d, "n_items": len(gd), "n_valid": len(v),
                                "mae": np.mean(np.abs(x - y)) if len(v) else np.nan,
                                "rmse": np.sqrt(np.mean((x - y) ** 2)) if len(v) else np.nan,
                                "pearson": corr(x, y, "p"), "spearman": corr(x, y, "s"),
                                "pred_mean": x.mean() if len(v) else np.nan,
                                "pred_sd": x.std(ddof=1) if len(v) > 1 else np.nan,
                                "pred_n_unique": len(np.unique(x)),
                                "target_mean": y.mean() if len(v) else np.nan,
                                "zero_rate": float(np.mean(x == 0)) if len(v) else np.nan,
                                "const_mae": np.mean(np.abs(train_mean[d] - y)) if len(v) else np.nan,
                                "const_rmse": np.sqrt(np.mean((train_mean[d] - y) ** 2)) if len(v) else np.nan})
            subsets = {"own": KD[key]}
            if key == "sm11":
                subsets.update({"sel4": SM4, "unsel7": SM7})
            pdm = pd.DataFrame([p for p in per_dim if p["model"] == model and p["iteration"] == it and
                                p["prompt"] == key and p["items"] == items and p["target"] == tgt])
            for sname, sd in subsets.items():
                gs = g[g.dim.isin(sd)]
                v = gs.dropna(subset=["pred"])
                x, y = v.pred.to_numpy(float), v[tgt].to_numpy(float)
                cm = np.array([train_mean[d] for d in v.dim])
                pr, prc, n_undef_prof = [], [], 0
                wide_p = gs.pivot(index="word", columns="dim", values="pred")[sd]
                wide_t = gs.pivot(index="word", columns="dim", values=tgt)[sd]
                mu = np.array([train_mean[d] for d in sd])
                for w in wide_p.index:
                    p_, t_ = wide_p.loc[w].to_numpy(float), wide_t.loc[w].to_numpy(float)
                    if np.isnan(p_).any():
                        continue
                    r1, r2 = corr(p_, t_, "p"), corr(p_ - mu, t_ - mu, "p")
                    if np.isnan(r1):
                        n_undef_prof += 1
                    else:
                        pr.append(r1)
                    if not np.isnan(r2):
                        prc.append(r2)
                pd_s = pdm[pdm.dim.isin(sd)]
                summ.append({"model": model, "iteration": it, "prompt": key, "items": items, "target": tgt,
                             "subset": sname, "n_dims": len(sd), "n_items": gs.word.nunique(),
                             "n_valid_cells": len(v), "cell_valid_rate": len(v) / len(gs) if len(gs) else np.nan,
                             "mae": np.mean(np.abs(x - y)) if len(v) else np.nan,
                             "rmse": np.sqrt(np.mean((x - y) ** 2)) if len(v) else np.nan,
                             "const_mae": np.mean(np.abs(cm - y)) if len(v) else np.nan,
                             "const_rmse": np.sqrt(np.mean((cm - y) ** 2)) if len(v) else np.nan,
                             "mean_dim_pearson": pd_s.pearson.mean(), "mean_dim_spearman": pd_s.spearman.mean(),
                             "n_dims_corr_undefined": int(pd_s.pearson.isna().sum()),
                             "mean_profile_r": np.mean(pr) if pr else np.nan, "n_profiles": len(pr),
                             "n_profiles_undefined": n_undef_prof,
                             "mean_centered_profile_r": np.mean(prc) if prc else np.nan,
                             "zero_rate": float(np.mean(x == 0)) if len(v) else np.nan,
                             "pred_mean": x.mean() if len(v) else np.nan,
                             "pred_sd_mean_over_dims": pd_s.pred_sd.mean()})
    per_dim_df = pd.DataFrame(per_dim)
    S = pd.DataFrame(summ)
    if saved_control_per_dim is not None and "prompt" in saved_control_per_dim.columns:
        keep = saved_control_per_dim[saved_control_per_dim.prompt.isin(["ctrl_a", "ctrl_b"])]
        if len(keep):
            per_dim_df = pd.concat([per_dim_df, keep], ignore_index=True)
    if saved_control_summary is not None and "prompt" in saved_control_summary.columns:
        keep = saved_control_summary[saved_control_summary.prompt.isin(["ctrl_a", "ctrl_b"])]
        if len(keep):
            S = pd.concat([S, keep.drop(columns=["mae_minus_const"], errors="ignore")], ignore_index=True)
    per_dim_df.to_csv(out / "metrics_per_dim.csv", index=False)
    S["mae_minus_const"] = S.mae - S.const_mae
    S.to_csv(out / "metrics_summary.csv", index=False)
    print(S[(S.subset != "x")].round(3).to_string(max_rows=60))


if __name__ == "__main__":
    main()
