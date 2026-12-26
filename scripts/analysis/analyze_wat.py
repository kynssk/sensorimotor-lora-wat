"""Descriptive WAT analysis, baseline vs fine-tuned.

Usage:
  python scripts/analyze_wat.py \
      --baseline results/baseline/wat/main_v1/parsed.csv \
      --finetuned results/finetuned/wat/main_v1/parsed.csv \
      --words Joy Surprise Sadness --middle Surprise --ends Joy Sadness \
      --out analysis/wat/main_v1

Betweenness of `--middle` relative to the two `--ends`, per valid trial and per axis:
  strictly_between  min(end) < middle < max(end)
  on_boundary       middle equals exactly one end value (ends differ)
  all_equal         middle and both ends share the same value
  ends_equal_middle_differs
  outside           otherwise
  exact_midpoint    (flag) middle == (end1 + end2) / 2 with ends differing
Only trials with valid coordinates for all words (valid_trial) are analysed. No significance tests.
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ROOT

LIM = (-10, 10)
CATS = ["strictly_between", "on_boundary", "all_equal", "ends_equal_middle_differs", "outside"]


def classify(m, a, b):
    if a == b:
        return "all_equal" if m == a else "ends_equal_middle_differs"
    if min(a, b) < m < max(a, b):
        return "strictly_between"
    if m == a or m == b:
        return "on_boundary"
    return "outside"


def save_fig(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--finetuned", required=True)
    ap.add_argument("--words", nargs="+", default=["Joy", "Surprise", "Sadness"])
    ap.add_argument("--middle", default="Surprise")
    ap.add_argument("--ends", nargs=2, default=["Joy", "Sadness"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--criterion", choices=["loose", "strict"], default="loose",
                    help="loose: all words parsed/in range/not truncated; strict: additionally exact format, no extra text")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    W = args.words
    conds = {"baseline": args.baseline, "finetuned": args.finetuned}
    data = {c: pd.read_csv(ROOT / p, keep_default_na=False, na_values=[""]) for c, p in conds.items()}
    synthetic = any("synthetic" in d.columns and d["synthetic"].astype(bool).any() for d in data.values())
    tag = "SYNTHETIC DATA - NOT REAL RESULTS" if synthetic else ""

    validity, desc, diffs, between = [], [], [], []
    valid = {}
    for c, d in data.items():
        keep = d.valid_trial.astype(bool)
        if args.criterion == "strict":
            keep &= d.strict_format.astype(bool)
        v = d[keep].copy()
        valid[c] = v
        validity.append({"condition": c, "n_trials": len(d), "n_valid": len(v),
                         "success_rate": len(v) / len(d) if len(d) else np.nan,
                         "n_strict_format": int(d.strict_format.astype(bool).sum()),
                         "n_truncated": int(d.truncated.astype(bool).sum()),
                         **{f"{w}_issue_counts": json.dumps(d[f"{w}_issue"].replace("", "ok").value_counts().to_dict())
                            for w in W}})
        for w in W:
            for ax in ("x", "y"):
                s = v[f"{w}_{ax}"].astype(float)
                desc.append({"condition": c, "word": w, "axis": ax, "n": len(s), "mean": s.mean(), "sd": s.std(ddof=1),
                             "median": s.median(), "q25": s.quantile(.25), "q75": s.quantile(.75),
                             "min": s.min(), "max": s.max(), "n_unique": s.nunique()})
        for i, a in enumerate(W):
            for b in W[i + 1:]:
                dy = v[f"{a}_y"].astype(float) - v[f"{b}_y"].astype(float)
                diffs.append({"condition": c, "pair": f"{a}_y - {b}_y", "n": len(dy), "mean": dy.mean(),
                              "sd": dy.std(ddof=1), "median": dy.median(), "prop_positive": (dy > 0).mean(),
                              "prop_zero": (dy == 0).mean(), "prop_negative": (dy < 0).mean()})
        for ax in ("x", "y"):
            m, e1, e2 = (v[f"{w}_{ax}"].astype(float) for w in (args.middle, *args.ends))
            cats = [classify(*t) for t in zip(m, e1, e2)]
            mid = [(a != b) and (mm == (a + b) / 2) for mm, a, b in zip(m, e1, e2)]
            n = len(cats)
            row = {"condition": c, "axis": ax, "n_valid": n}
            for k in CATS:
                row[f"n_{k}"] = cats.count(k)
                row[f"prop_{k}"] = cats.count(k) / n if n else np.nan
            row["n_between_incl_boundary"] = row["n_strictly_between"] + row["n_on_boundary"]
            row["prop_between_incl_boundary"] = row["n_between_incl_boundary"] / n if n else np.nan
            row["n_exact_midpoint"] = int(sum(mid))
            row["prop_exact_midpoint"] = sum(mid) / n if n else np.nan
            between.append(row)
            v[f"between_{ax}"] = cats
            v[f"exact_midpoint_{ax}"] = mid
        v.to_csv(out / f"valid_trials_{c}.csv", index=False)

    pd.DataFrame(validity).to_csv(out / "validity.csv", index=False)
    D = pd.DataFrame(desc)
    D.to_csv(out / "descriptives.csv", index=False)
    D.pivot_table(index="word", columns=["condition", "axis"], values="mean").to_csv(out / "mean_coordinates.csv")
    pd.DataFrame(diffs).to_csv(out / "y_differences.csv", index=False)
    pd.DataFrame(between).to_csv(out / "betweenness.csv", index=False)

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    for ax, (c, v) in zip(axes, valid.items()):
        for k, w in enumerate(W):
            pts = v[[f"{w}_x", f"{w}_y"]].astype(float)
            cnt = pts.value_counts().reset_index(name="n")
            ax.scatter(cnt[f"{w}_x"], cnt[f"{w}_y"], s=20 + 15 * cnt["n"], alpha=0.45, color=colors[k], label=w)
            if len(pts):
                ax.scatter(*pts.mean().to_numpy(), marker="X", s=140, color=colors[k], edgecolor="black")
        ax.axhline(0, color="grey", lw=0.5)
        ax.axvline(0, color="grey", lw=0.5)
        ax.set_xlim(*LIM)
        ax.set_ylim(*LIM)
        ax.set_aspect("equal")
        ax.set_title(f"{c} (valid n={len(v)}); marker area ~ count, X = mean")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    axes[0].legend(loc="lower left")
    fig.suptitle(tag, color="red")
    save_fig(fig, out / "coordinates_scatter")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, axis in zip(axes, ("x", "y")):
        pos, labels, series = [], [], []
        for k, w in enumerate(W):
            for j, c in enumerate(conds):
                series.append(valid[c][f"{w}_{axis}"].astype(float).to_numpy())
                pos.append(k * 3 + j)
                labels.append(f"{w}\n{c[:4]}")
        ax.boxplot([s if len(s) else [np.nan] for s in series], positions=pos, widths=0.7)
        for p, s in zip(pos, series):
            ax.scatter(p + np.random.default_rng(0).uniform(-0.15, 0.15, len(s)), s, s=6, alpha=0.4)
        ax.set_xticks(pos, labels, fontsize=7)
        ax.set_ylim(*LIM)
        ax.set_title(f"{axis} coordinate by word and condition")
    fig.suptitle(tag, color="red")
    save_fig(fig, out / "coordinates_box")

    (out / "analysis_meta.json").write_text(json.dumps({**conds, "words": W, "middle": args.middle,
                                                        "ends": args.ends, "criterion": args.criterion, "synthetic": synthetic}, indent=2))
    pd.set_option("display.width", 220)
    print(tag)
    print(pd.DataFrame(validity).iloc[:, :6].to_string(index=False))
    print(D.pivot_table(index="word", columns=["condition", "axis"], values="mean").round(2))
    print(pd.DataFrame(between)[["condition", "axis", "n_valid", "n_strictly_between", "n_on_boundary",
                                 "n_all_equal", "n_outside", "n_exact_midpoint"]].to_string(index=False))


if __name__ == "__main__":
    main()
