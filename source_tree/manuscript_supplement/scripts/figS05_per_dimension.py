"""Supplementary Fig. S5: per-dimension Pearson r between predicted and true ratings (Test, iteration 1500).

Own-task prompt, true targets, from <phase>/analysis/<seed>/rating/metrics_per_dim.csv. Seed points (s1 open,
s2-s5 filled), mean +/- SD over s2-s5, Baseline (iteration 0, shared) as a dotted segment per dimension.
Correlations that are undefined because every prediction was identical (pred_n_unique = 1) are labelled.
"""

from supp_style import (ALL_SEEDS, BASELINE_STYLE, DATA_DIR, DIM_LABEL, LABEL, MEAN_COLOR, OWN_PROMPT, P2A, P2B,
                        SEEDS, SEED_COLOR, SM11, SM4, apply_style, rel, save_figure, seed_handles)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC = {s: (P2A if s == "s1" else P2B) / f"analysis/{s}/rating/metrics_per_dim.csv" for s in ALL_SEEDS}
CA, CB = ["AoA", "Prevalence", "LDT_RT", "LDT_ACC"], ["Zipf", "NLett", "PhonN", "NMorph"]
PANELS = [("A  Sensorimotor (11 dimensions)", ["sm_full", "shuffled_full"], SM11, "sm11"),
          ("B  Sensorimotor (4 dimensions)", ["sm_reduced", "shuffled_reduced"], SM4, "sm4"),
          ("C  Control A", ["control_a"], CA, "ctrl_a"),
          ("D  Control B", ["control_b"], CB, "ctrl_b")]
MARK = {"sm_full": "o", "sm_reduced": "o", "shuffled_full": "^", "shuffled_reduced": "^",
        "control_a": "o", "control_b": "o"}
OFF = {"s1": -0.12, "s2": -0.06, "s3": 0.0, "s4": 0.06, "s5": 0.12}


def load():
    rows = []
    for s in ALL_SEEDS:
        d = pd.read_csv(SRC[s])
        d = d[(d["items"] == "test") & (d.iteration == 1500) & (d.target == "true")]
        for c, p in OWN_PROMPT.items():
            part = d[(d.model == c) & (d.prompt == p)]
            for _, r in part.iterrows():
                rows.append(dict(seed=s, condition=c, dim=r.dim, value=r.pearson, pred_n_unique=int(r.pred_n_unique),
                                 n_valid=int(r.n_valid), source=rel(SRC[s])))
    v = pd.DataFrame(rows)
    assert len(v) == 5 * 38
    d = pd.read_csv(SRC["s1"])
    b = d[(d.model == "baseline") & (d["items"] == "test") & (d.target == "true")]
    base = b[["prompt", "dim", "pearson"]].rename(columns={"pearson": "baseline_pearson"})
    base["source"] = rel(SRC["s1"])
    return v, base


def main():
    v, base = load()
    summ = v[v.seed.isin(SEEDS)].groupby(["condition", "dim"]).value.agg(
        mean="mean", sd=lambda x: x.std(ddof=1), n_defined="count").reset_index()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    v.to_csv(DATA_DIR / "figS05_per_dim_seed_values.csv", index=False, float_format="%.6f")
    summ.to_csv(DATA_DIR / "figS05_per_dim_summary_s2_s5.csv", index=False, float_format="%.6f")
    base.to_csv(DATA_DIR / "figS05_baseline_per_dim.csv", index=False, float_format="%.6f")

    apply_style(11)
    fig = plt.figure(figsize=(11.5, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], width_ratios=[1.25, 1, 1], hspace=0.72, wspace=0.12)
    axes = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]),
            fig.add_subplot(gs[1, 2])]
    for ax, (title, conds, dims, prompt) in zip(axes, PANELS):
        k = len(conds)
        for j, dim in enumerate(dims):
            bv = base[(base.prompt == prompt) & (base.dim == dim)].baseline_pearson
            assert len(bv) == 1
            ax.plot([j - 0.42, j + 0.42], [bv.iloc[0]] * 2, zorder=1, **{**BASELINE_STYLE, "lw": 1.6})
            for ci, c in enumerate(conds):
                x0 = j + (ci - (k - 1) / 2) * 0.42
                for s in ALL_SEEDS:
                    r = v[(v.seed == s) & (v.condition == c) & (v.dim == dim)].iloc[0]
                    if np.isnan(r.value):
                        continue
                    if s == "s1":
                        ax.plot(x0 + OFF[s], r.value, MARK[c], markersize=5.5, markerfacecolor="white",
                                markeredgecolor="#000000", markeredgewidth=1.0, zorder=4)
                    else:
                        ax.plot(x0 + OFF[s], r.value, MARK[c], markersize=5.5, color=SEED_COLOR[s],
                                markeredgecolor="white", markeredgewidth=0.5, zorder=3)
                sr = summ[(summ.condition == c) & (summ.dim == dim)].iloc[0]
                if sr.n_defined == 0:
                    ax.text(x0, 0.03, "constant\nprediction", rotation=90, ha="center", va="bottom", fontsize=7,
                            color="#555555")
                    continue
                ax.errorbar(x0 + 0.2, sr["mean"], yerr=sr["sd"], fmt="none", ecolor=MEAN_COLOR, elinewidth=1.3,
                            capsize=2.5, zorder=5)
                ax.plot(x0 + 0.2, sr["mean"], marker=MARK[c], markersize=6.5, color=MEAN_COLOR, zorder=6)
        ax.axhline(0, color="#777777", lw=1.0, zorder=0)
        ax.set_xticks(range(len(dims)))
        ax.set_xticklabels([DIM_LABEL.get(d, d) for d in dims], rotation=30, ha="right", fontsize=9.5)
        ax.set_xlim(-0.6, len(dims) - 0.4)
        ax.set_ylim(-0.32, 1.0)
        ax.set_yticks([-0.25, 0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(axis="y", color="#E6E6E6", lw=0.7, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
        if ax in (axes[0], axes[1]):
            ax.set_ylabel("Pearson r (Test, iteration 1500)")
        else:
            ax.tick_params(axis="y", labelleft=False)
        if k == 2:
            ax.text(0.99, 0.98, f"left: {LABEL[conds[0]]} (○)\nright: {LABEL[conds[1]]} (△)",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color="#333333")
    h = seed_handles(ALL_SEEDS)
    h += [plt.Line2D([0], [0], color=MEAN_COLOR, marker="o", ls="", markersize=6.5, label="Mean ± SD (s2–s5)"),
          plt.Line2D([0], [0], label="Baseline (no fine-tuning)", **{**BASELINE_STYLE, "lw": 1.6})]
    fig.legend(handles=h, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.04), fontsize=9.5,
               columnspacing=1.0, handletextpad=0.4)
    save_figure(fig, "figS05_per_dimension_r")
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
