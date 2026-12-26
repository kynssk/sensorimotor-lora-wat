"""Supplementary Fig. S1: selection of the four sensorimotor dimensions (Phase 1B.2, final design).

A: mean 5-fold CV R^2 (predicting the 7 unselected dimensions from the 4 selected ones) for all 150
   two-sensory + two-action (S2+M2) combinations, ranked; the selected combination is highlighted.
B: top 10 combinations with their rank stability over the 20 resamples (80% of Train) saved by Phase 1B.2.
Reads saved Phase 1B.2 tables only; no recomputation.
"""

import json

from supp_style import DATA_DIR, DIM_LABEL, ROOT, SM4, apply_style, rel, save_figure

import matplotlib.pyplot as plt
import pandas as pd

T = ROOT / "phase1b2" / "tables"
SRC_ALL = T / "dim_combo_results_s2m2.csv"
SRC_ALL330 = T / "dim_combo_results_all330.csv"
SRC_STAB = T / "stability_combo_ranks_s2m2.csv"
SRC_META = T / "stability_meta.json"
SELECTED = "|".join(SM4)
HIGHLIGHT = "#0072B2"


def nice(combo):
    return " + ".join(DIM_LABEL.get(d, d) for d in combo.split("|"))


def main():
    res = pd.read_csv(SRC_ALL).sort_values("rank_cv_r2")
    stab = pd.read_csv(SRC_STAB)
    meta = json.loads(SRC_META.read_text())
    all330 = pd.read_csv(SRC_ALL330)
    assert len(res) == 150 and res.constrained_s2m2.all()
    assert res.iloc[0].combo == SELECTED
    best330 = all330.sort_values("mean_cv_r2", ascending=False).iloc[0]

    data = res[["combo", "rank_cv_r2", "mean_cv_r2", "min_cv_r2", "fold_mean_r2_sd"]].merge(
        stab[["combo", "mean_rank", "best_rank", "worst_rank", "pct_top1", "pct_top10"]], on="combo", how="left")
    data["selected"] = data.combo == SELECTED
    data["source"] = f"{rel(SRC_ALL)}; {rel(SRC_STAB)} (n_boot={meta['n_boot']}, sample_frac={meta['sample_frac']})"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    data.to_csv(DATA_DIR / "figS01_dim_selection.csv", index=False, float_format="%.10f")

    apply_style(11)
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(12.0, 4.3), gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 1.05})
    sel = data[data.selected]
    axa.scatter(data.rank_cv_r2, data.mean_cv_r2, s=12, color="#9A9A9A", edgecolor="none", zorder=2)
    axa.scatter(sel.rank_cv_r2, sel.mean_cv_r2, s=46, color=HIGHLIGHT, edgecolor="white", zorder=3)
    axa.axhline(best330.mean_cv_r2, color="#777777", lw=1.0, ls="--", zorder=1)
    axa.text(152, best330.mean_cv_r2 + 0.003, f"Best of all 330 combinations: {best330.mean_cv_r2:.3f}",
             ha="right", va="bottom", fontsize=8.5, color="#555555")
    axa.text(9, sel.mean_cv_r2.iloc[0] - 0.002,
             f"Selected: {nice(SELECTED)}\n(rank 1, mean CV $R^2$ = {sel.mean_cv_r2.iloc[0]:.3f})",
             ha="left", va="top", fontsize=8.8, color=HIGHLIGHT)
    axa.set_xlabel("Rank among 150 S2+M2 combinations")
    axa.set_ylabel("Mean 5-fold CV $R^2$\n(7 unselected dimensions)")
    axa.set_xlim(-4, 154)
    axa.set_title("A", loc="left", fontweight="bold")

    top = data.head(10).iloc[::-1].reset_index(drop=True)
    for i, r in top.iterrows():
        c = HIGHLIGHT if r.selected else "#555555"
        axb.plot([r.mean_cv_r2], [i], "o", color=c, markersize=6.5, markeredgecolor="white")
        axb.text(0.375, i, f"{r.pct_top1 * 100:.0f}%   {r.mean_rank:.2f} ({int(r.best_rank)}–{int(r.worst_rank)})",
                 va="center", ha="left", fontsize=8.5, color=c)
    axb.set_yticks(range(len(top)))
    axb.set_yticklabels([nice(c) for c in top.combo], fontsize=8.5)
    for lab, r in zip(axb.get_yticklabels(), top.itertuples()):
        if r.selected:
            lab.set_color(HIGHLIGHT)
            lab.set_fontweight("bold")
    axb.set_xlim(0.330, 0.372)
    axb.set_xticks([0.335, 0.345, 0.355, 0.365])
    axb.set_xlabel("Mean 5-fold CV $R^2$")
    axb.text(0.375, len(top) - 0.35, "top-1   mean rank\nrate    (range)", fontsize=8.5, va="bottom", ha="left",
             color="#333333")
    axb.set_title("B", loc="left", fontweight="bold")
    axb.grid(axis="x", color="#E6E6E6", lw=0.7, zorder=0)
    for ax in (axa, axb):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axb.set_ylim(-0.6, len(top) - 0.1)
    for t in axb.texts:
        t.set_clip_on(False)
    save_figure(fig, "figS01_dim_selection")
    print("selected", SELECTED, float(sel.mean_cv_r2.iloc[0]), "top1 rate", float(sel.pct_top1.iloc[0]),
          "best330", best330.combo, float(best330.mean_cv_r2))


if __name__ == "__main__":
    main()
