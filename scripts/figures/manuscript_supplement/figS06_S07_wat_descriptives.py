"""Supplementary Fig. S6 (emotion-word learning curves) and Fig. S7 (pairwise distances), relaxed criterion.

S6a-d: mean y of Joy, Surprise, Sadness and the Joy - Surprise y difference across iterations 200-1500
       (phase2b/analysis/experimental/wat_learning_curves.csv; Joy - Sadness is manuscript Figure 5).
S7:    Euclidean distances between emotion words at iteration 1500 (wat_pairwise.csv euclid_*_mean) and their
       mean (wat_spatial.csv mean_pairwise_euclid; equality re-checked in analysis/oi12_distances).
Body versions: s2-s5 with mean +/- SD. Electronic-appendix versions (*_with_s1): s1 overlaid with open markers;
mean and SD remain s2-s5. Descriptive only; no tests.
"""

from supp_style import (ALL_SEEDS, CONDITIONS, DATA_DIR, EXP, SEEDS, apply_style, base_handle, curve_grid,
                        draw_group_row, group_axes, rel, save_figure, sd_handle, seed_handles, seed_summary)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LC, PW, SP = EXP / "wat_learning_curves.csv", EXP / "wat_pairwise.csv", EXP / "wat_spatial.csv"
CRIT, ITS = "relaxed", [200, 500, 1000, 1500]
CURVES = [("Joy_y", "figS06a_joy_y", "Joy (mean y)"), ("Surprise_y", "figS06b_surprise_y", "Surprise (mean y)"),
          ("Sadness_y", "figS06c_sadness_y", "Sadness (mean y)"),
          ("JoySur_y", "figS06d_joy_minus_surprise_y", "Joy − Surprise\n(y difference)")]
DIST = [("euclid_JoySad_mean", PW, "Joy–Sadness"), ("euclid_JoySur_mean", PW, "Joy–Surprise"),
        ("euclid_SurSad_mean", PW, "Surprise–Sadness"), ("mean_pairwise_euclid", SP, "Mean of\nthree pairs")]


def shared_baseline(df, col):
    b = df[(df.model == "baseline") & (df.iteration == 0) & (df.criterion == CRIT)]
    assert sorted(b.seed) == ALL_SEEDS and b[col].nunique() == 1
    return float(b[col].iloc[0]), int(b.n_valid.iloc[0] if "n_valid" in b else b.n.iloc[0])


def curves():
    lc = pd.read_csv(LC)
    lc = lc[lc.criterion == CRIT]
    rows, bases = [], []
    for col, name, lab in CURVES:
        v = lc[lc.model.isin(CONDITIONS) & lc.iteration.isin(ITS)].rename(columns={"model": "condition"})
        v = v.assign(value=v[col], quantity=col)[["seed", "condition", "iteration", "quantity", "value", "n_valid"]]
        assert len(v) == 5 * 6 * 4
        b, nb = shared_baseline(lc, col)
        bases.append(dict(quantity=col, baseline=b, n_valid=nb, source=rel(LC)))
        rows.append(v)
        for seeds, suffix in ((SEEDS, ""), (ALL_SEEDS, "_with_s1")):
            fig, summ = curve_grid(v, lab, ITS, (110, 1590), baseline={c: b for c in CONDITIONS}, seeds=seeds)
            save_figure(fig, name + suffix)
    allv = pd.concat(rows).assign(source=rel(LC), criterion=CRIT)
    allv.to_csv(DATA_DIR / "figS06_seed_values.csv", index=False, float_format="%.6f")
    summ = seed_summary(allv, SEEDS, keys=("quantity", "condition", "iteration"))
    summ.to_csv(DATA_DIR / "figS06_summary_s2_s5.csv", index=False, float_format="%.6f")
    pd.DataFrame(bases).to_csv(DATA_DIR / "figS06_baseline.csv", index=False, float_format="%.6f")


def distances():
    rows, bases = [], {}
    for col, src, lab in DIST:
        d = pd.read_csv(src)
        d = d[d.criterion == CRIT]
        v = d[d.model.isin(CONDITIONS) & (d.iteration == 1500)].rename(columns={"model": "condition"})
        v = v.assign(value=v[col], quantity=col, n_valid=v.n)[["seed", "condition", "quantity", "value", "n_valid"]]
        assert len(v) == 30
        b = d[(d.model == "baseline") & (d.iteration == 0)]
        assert sorted(b.seed) == ALL_SEEDS and b[col].round(12).nunique() == 1
        bases[col] = float(b[col].iloc[0])
        rows.append(v.assign(source=rel(src)))
    v = pd.concat(rows)
    v.to_csv(DATA_DIR / "figS07_seed_values.csv", index=False, float_format="%.6f")
    summ = seed_summary(v.assign(iteration=1500), SEEDS, keys=("quantity", "condition"))
    summ.to_csv(DATA_DIR / "figS07_summary_s2_s5.csv", index=False, float_format="%.6f")
    pd.DataFrame([dict(quantity=k, baseline=b) for k, b in bases.items()]).to_csv(
        DATA_DIR / "figS07_baseline.csv", index=False, float_format="%.6f")
    hi = max(v.value.max(), (summ["mean"] + summ["sd"]).max(), max(bases.values()))
    ylim = (0, 3 * np.ceil(hi / 3 + 0.05))
    for seeds, suffix in ((SEEDS, ""), (ALL_SEEDS, "_with_s1")):
        apply_style(12)
        row_h, gap, top = 1.3, 0.3, 0.95
        H = top + 4 * row_h + 3 * gap + 1.35 + (0.36 if "s1" in seeds else 0)
        fig = plt.figure(figsize=(7.4, H))
        for k, (col, _, lab) in enumerate(DIST):
            t = top + k * (row_h + gap)
            axs = group_axes(fig, 0.17, 0.985, 1 - (t + row_h) / H, 1 - t / H)
            draw_group_row(axs, v[v.quantity == col], summ[summ.quantity == col], bases[col], ylim, seeds,
                           show_titles=(k == 0), show_xticks=(k == 3), zero_line=False)
            axs[0].set_yticks(np.arange(0, ylim[1] + 1e-9, 6))
            axs[0].set_ylabel(lab, fontsize=12)
        fig.text(0.012, 1 - (top + 2 * row_h + 1.5 * gap) / H, "Euclidean distance (iteration 1500)", rotation=90,
                 va="center", ha="left", fontsize=12.5)
        mean_lab = "Mean ± SD (s2–s5)" if "s1" in seeds else "Mean ± SD"
        rows_leg = [seed_handles(seeds), [sd_handle(mean_lab), base_handle()]]
        for j, handles in enumerate(rows_leg[::-1]):
            fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
                       bbox_to_anchor=(0.55, j * 0.36 / H), columnspacing=1.0, handlelength=1.6, handletextpad=0.4,
                       fontsize=10.5)
        save_figure(fig, "figS07_pair_distances" + suffix)
    print(summ.round(2).to_string())


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    apply_style(12)
    curves()
    distances()


if __name__ == "__main__":
    main()
