"""Descriptive comparison of model vs human sensorimotor ratings, baseline vs fine-tuned.

Usage:
  python scripts/analyze_rating.py \
      --baseline results/baseline/rating/main/parsed.csv \
      --finetuned results/finetuned/rating/main/parsed.csv \
      --out analysis/rating/main

Outputs (CSV + figures as PDF and PNG):
  metrics_all_valid.csv    per condition x dimension, using each condition's own valid responses
  metrics_common.csv       per dimension, restricted to items valid in both conditions
  validity.csv             valid responses and success rate per condition x dimension
  scatter_<condition>.pdf/png
No significance tests: there is one model and one training run.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import ROOT, dimension_names, load_experiment_config


def metrics(h, m):
    n = len(h)
    if n < 3:
        return {"n": n, "pearson_r": np.nan, "spearman_rho": np.nan,
                "mae": float(np.mean(np.abs(m - h))) if n else np.nan,
                "rmse": float(np.sqrt(np.mean((m - h) ** 2))) if n else np.nan}
    const = np.ptp(m) == 0 or np.ptp(h) == 0
    return {
        "n": n,
        "pearson_r": np.nan if const else float(stats.pearsonr(h, m).statistic),
        "spearman_rho": np.nan if const else float(stats.spearmanr(h, m).statistic),
        "mae": float(np.mean(np.abs(m - h))),
        "rmse": float(np.sqrt(np.mean((m - h) ** 2))),
        "model_sd": float(np.std(m, ddof=1)),
        "model_constant": bool(np.ptp(m) == 0),
    }


def save_fig(fig, path_stem):
    for ext in ("pdf", "png"):
        fig.savefig(f"{path_stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--finetuned", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--criterion", choices=["loose", "strict"], default="loose",
                    help="strict: keep only responses whose format is exactly 11 lines 'Dimension: number'")
    args = ap.parse_args()
    cfg = load_experiment_config(args.config)
    dims = dimension_names(cfg)
    lo, hi = cfg["dimensions"]["scale"]["min"], cfg["dimensions"]["scale"]["max"]
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    data = {c: pd.read_csv(ROOT / p, keep_default_na=False, na_values=[""], dtype={"word": str})
            for c, p in (("baseline", args.baseline), ("finetuned", args.finetuned))}
    if args.criterion == "strict":
        for c, d in data.items():
            d["all_dimensions_valid"] = d.all_dimensions_valid.astype(bool) & d.strict_format.astype(bool)
            for dim in dims:
                d.loc[~d.strict_format.astype(bool), f"{dim}_model"] = np.nan
    synthetic = any("synthetic" in d.columns and d["synthetic"].astype(bool).any() for d in data.values())
    tag = "SYNTHETIC DATA - NOT REAL RESULTS" if synthetic else ""
    if set(data["baseline"].word) != set(data["finetuned"].word):
        print("WARNING: baseline and fine-tuned item sets differ")

    rows, val_rows = [], []
    for c, d in data.items():
        for dim in dims:
            ok = d[f"{dim}_model"].notna() & ~d["truncated"].astype(bool)
            val_rows.append({"condition": c, "dimension": dim, "n_items": len(d), "n_valid": int(ok.sum()),
                             "success_rate": ok.mean() if len(d) else np.nan})
            rows.append({"condition": c, "dimension": dim,
                         **metrics(d.loc[ok, f"{dim}_human"].to_numpy(float), d.loc[ok, f"{dim}_model"].to_numpy(float))})
        val_rows.append({"condition": c, "dimension": "ALL_11_VALID", "n_items": len(d),
                         "n_valid": int(d.all_dimensions_valid.astype(bool).sum()),
                         "success_rate": d.all_dimensions_valid.astype(bool).mean() if len(d) else np.nan})
    pd.DataFrame(val_rows).to_csv(out / "validity.csv", index=False)
    m_all = pd.DataFrame(rows)
    m_all.to_csv(out / "metrics_all_valid.csv", index=False)

    b, f = (data[c].set_index("word") for c in ("baseline", "finetuned"))
    common_rows = []
    for dim in dims:
        words = sorted(set(b.index[b[f"{dim}_model"].notna() & ~b.truncated.astype(bool)])
                       & set(f.index[f[f"{dim}_model"].notna() & ~f.truncated.astype(bool)]))
        h = b.loc[words, f"{dim}_human"].to_numpy(float)
        mb = metrics(h, b.loc[words, f"{dim}_model"].to_numpy(float))
        mf = metrics(h, f.loc[words, f"{dim}_model"].to_numpy(float))
        row = {"dimension": dim, "n_common": len(words)}
        for k in ("pearson_r", "spearman_rho", "mae", "rmse"):
            row[f"{k}_baseline"], row[f"{k}_finetuned"] = mb[k], mf[k]
            row[f"{k}_diff_ft_minus_base"] = mf[k] - mb[k]
        common_rows.append(row)
    m_common = pd.DataFrame(common_rows)
    m_common.to_csv(out / "metrics_common.csv", index=False)

    for c, d in data.items():
        fig, axes = plt.subplots(3, 4, figsize=(13, 10), sharex=True, sharey=True)
        for ax, dim in zip(axes.flat, dims):
            ok = d[f"{dim}_model"].notna()
            ax.scatter(d.loc[ok, f"{dim}_human"], d.loc[ok, f"{dim}_model"], s=8, alpha=0.5)
            ax.plot([lo, hi], [lo, hi], color="grey", lw=0.8, ls="--")
            r = m_all.query("condition == @c and dimension == @dim").iloc[0]
            ax.set_title(f"{dim}  r={r.pearson_r:.2f}  n={r.n}", fontsize=9)
            ax.set_xlim(lo - 0.2, hi + 0.2)
            ax.set_ylim(lo - 0.2, hi + 0.2)
            ax.set_aspect("equal")
        axes.flat[-1].axis("off")
        fig.supxlabel("Human rating (Lancaster norms)")
        fig.supylabel("Model rating")
        fig.suptitle(f"Sensorimotor ratings: {c}  {tag}", color="red" if synthetic else "black")
        save_fig(fig, out / f"scatter_{c}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(dims))
    for ax, k in zip(axes, ("pearson_r", "mae")):
        ax.bar(x - 0.2, m_common[f"{k}_baseline"], 0.4, label="baseline")
        ax.bar(x + 0.2, m_common[f"{k}_finetuned"], 0.4, label="fine-tuned")
        ax.set_xticks(x, dims, rotation=45, ha="right")
        ax.set_title(f"{k} (items valid in both conditions)")
    axes[0].legend()
    fig.suptitle(tag, color="red")
    save_fig(fig, out / "metrics_common_bars")

    (out / "analysis_meta.json").write_text(json.dumps(
        {"baseline": args.baseline, "finetuned": args.finetuned, "synthetic": synthetic}, indent=2))
    pd.set_option("display.width", 200)
    print(tag)
    print(pd.DataFrame(val_rows).to_string(index=False))
    print(m_common.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
