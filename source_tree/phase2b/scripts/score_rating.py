"""SM11 rating metrics using the Phase 2A definitions in analyze_rating.py.

Constant-predictor correlations are left undefined. They are not coded as zero.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from p2b_common import DATA, SM11, SM4, SM7


def corr(x, y, kind):
    from scipy import stats
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(stats.pearsonr(x, y)[0] if kind == "p" else stats.spearmanr(x, y)[0])


def train_means(train_csv=None):
    train = pd.read_csv(train_csv or DATA / "splits/train.csv", keep_default_na=False, na_values=[""])
    return {d: float(train[d].mean()) for d in SM11}


def score_raw(raw_path, test_csv=None, means=None):
    """Score one raw.jsonl of 11-d ratings against human Test values."""
    test = pd.read_csv(test_csv or DATA / "splits/test.csv", keep_default_na=False, na_values=[""]).set_index("word")
    means = means or train_means()
    recs = list({json.loads(l)["key"]: json.loads(l) for l in open(raw_path)}.values())
    rows = []
    n_strict = 0
    for r in recs:
        n_strict += bool(r.get("strict_format"))
        for d in SM11:
            rows.append({"word": r["key"], "dim": d, "pred": r["values"].get(d),
                         "true": float(test.loc[r["key"], d]),
                         "truncated": bool(r.get("truncated"))})
    L = pd.DataFrame(rows)
    per = []
    for d, g in L.groupby("dim"):
        v = g.dropna(subset=["pred"])
        x, y = v.pred.to_numpy(float), v.true.to_numpy(float)
        per.append({"dim": d, "n_valid": int(len(v)), "n_items": int(len(g)),
                    "mae": float(np.mean(np.abs(x - y))) if len(v) else np.nan,
                    "rmse": float(np.sqrt(np.mean((x - y) ** 2))) if len(v) else np.nan,
                    "pearson": corr(x, y, "p"), "spearman": corr(x, y, "s"),
                    "zero_rate": float(np.mean(x == 0)) if len(v) else np.nan,
                    "pred_mean": float(x.mean()) if len(v) else np.nan,
                    "pred_sd": float(x.std(ddof=1)) if len(v) > 1 else np.nan,
                    "pred_n_unique": int(len(np.unique(np.round(x, 10)))) if len(v) else 0,
                    "const_mae": float(np.mean(np.abs(means[d] - y))) if len(v) else np.nan,
                    "const_correlation": "undefined"})
    P = pd.DataFrame(per).set_index("dim").loc[SM11].reset_index()
    summaries = []
    for name, dims in (("all11", SM11), ("sel4", SM4), ("unsel7", SM7)):
        gs = L[L.dim.isin(dims)]
        v = gs.dropna(subset=["pred"])
        x, y = v.pred.to_numpy(float), v.true.to_numpy(float)
        cm = np.array([means[d] for d in v.dim])
        pd_s = P[P.dim.isin(dims)]
        wide_p = gs.pivot(index="word", columns="dim", values="pred")[dims]
        wide_t = gs.pivot(index="word", columns="dim", values="true")[dims]
        mu = np.array([means[d] for d in dims])
        prof, centered, n_undef = [], [], 0
        for w in wide_p.index:
            p_, t_ = wide_p.loc[w].to_numpy(float), wide_t.loc[w].to_numpy(float)
            if np.isnan(p_).any():
                continue
            r1, r2 = corr(p_, t_, "p"), corr(p_ - mu, t_ - mu, "p")
            if np.isnan(r1):
                n_undef += 1
            else:
                prof.append(r1)
            if not np.isnan(r2):
                centered.append(r2)
        summaries.append({
            "subset": name, "n_items": int(gs.word.nunique()), "n_valid_cells": int(len(v)),
            "cell_valid_rate": float(len(v) / len(gs)) if len(gs) else np.nan,
            "strict_format_rate": n_strict / len(recs) if recs else np.nan,
            "mae": float(np.mean(np.abs(x - y))) if len(v) else np.nan,
            "rmse": float(np.sqrt(np.mean((x - y) ** 2))) if len(v) else np.nan,
            "const_mae": float(np.mean(np.abs(cm - y))) if len(v) else np.nan,
            "const_correlation": "undefined",
            "mean_dim_pearson": float(pd_s.pearson.mean()),
            "mean_dim_spearman": float(pd_s.spearman.mean()),
            "n_dims_corr_undefined": int(pd_s.pearson.isna().sum()),
            "mean_profile_r": float(np.mean(prof)) if prof else np.nan,
            "mean_centered_profile_r": float(np.mean(centered)) if centered else np.nan,
            "n_profiles_undefined": n_undef,
            "zero_rate": float(np.mean(x == 0)) if len(v) else np.nan,
        })
    return P, pd.DataFrame(summaries), L


def write_score(raw_path, out_dir, label):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    P, S, L = score_raw(raw_path)
    P.to_csv(out_dir / "metrics_per_dim.csv", index=False)
    S.to_csv(out_dir / "metrics_summary.csv", index=False)
    meta = {"label": label, "raw": str(raw_path), "const_correlation": "undefined",
            "definition": "same cell MAE / per-dimension correlation / centered profile correlation as phase2a/scripts/analyze_rating.py"}
    (out_dir / "score_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return S
