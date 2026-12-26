"""Supplementary Fig. S8 (WAT validity, approved figure copied byte-for-byte), Fig. S9 (four planned contrasts
recomputed with all five seeds) and Fig. S10 (sensitivity forest plots).

S9:  A = Joy - Sadness y at iteration 1500 (relaxed, all valid trials) with mean +/- SD over s1-s5;
     B = seed-level paired differences, mean and 95% CI, Holm p over the 4 contrasts of the s1-s5 family
     (phase2b/analysis/experimental/tests_all_s1_s5.csv, differences_all_s1_s5.csv). s1 is included in these
     statistics and drawn with open markers.
S10: per contrast, 9 analysis variants = criterion (relaxed / normal / strict) x trial set (all valid trials,
     trials common to all conditions, pairwise common trials). all_valid and common_conditions Holm p are the
     saved values; pairwise Holm p are the supplementary manuscript-stage correction in
     analysis/oi13_holm_pairwise/pairwise_holm_family4.csv. a = s2-s5, b = s1-s5.
     Seeds with fewer than MIN_TRIALS trials in a contrast are flagged next to the estimate.
No new tests besides the approved pairwise Holm correction (computed in oi13_holm_pairwise.py).
"""

import hashlib
import shutil

from supp_style import (ALL_SEEDS, CONTRASTS, DATA_DIR, EXP, FIG_DIR, LABEL, MEAN_COLOR, ROOT, SEED_COLOR, SEEDS,
                        SUPP, ZERO_STYLE, apply_style, base_handle, ci_handle, draw_forest, draw_group_row, fmt,
                        fmt_p, group_axes, minus, rel, save_figure, sd_handle, seed_handles, seed_summary)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG6 = ROOT / "manuscript_figures/figure6_instruction_following/figures"
HOLM_PW = SUPP / "analysis/oi13_holm_pairwise/pairwise_holm_family4.csv"
CRITERIA = ["relaxed", "normal", "strict"]
TRIALSETS = [("all_valid", "all valid"), ("common_conditions", "common to all conditions"),
             ("pairwise", "pairwise common")]
MIN_TRIALS = 10
CNAME = {f"{a} - {b}": (a, b) for a, b in CONTRASTS}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def copy_fig8():
    rows = []
    for suffix, name in (("", "figS08_wat_validity_three_criteria"),
                         ("_with_s1", "figS08_wat_validity_three_criteria_with_s1")):
        out = FIG_DIR / name
        out.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "svg", "png"):
            src = FIG6 / f"figure6_supplement_wat_validity_three_criteria{suffix}.{ext}"
            dst = out / f"{name}.{ext}"
            shutil.copyfile(src, dst)
            rows.append(dict(copy=rel(dst), source=rel(src), sha256_source=sha(src), sha256_copy=sha(dst),
                             identical=sha(src) == sha(dst)))
    df = pd.DataFrame(rows)
    assert df.identical.all()
    df.to_csv(DATA_DIR / "figS08_copy_provenance.csv", index=False)


def fig9():
    tests = pd.read_csv(EXP / "tests_all_s1_s5.csv")
    diffs = pd.read_csv(EXP / "differences_all_s1_s5.csv")
    lc = pd.read_csv(EXP / "wat_learning_curves.csv")
    lc = lc[(lc.criterion == "relaxed")]
    v = lc[(lc.iteration == 1500) & (lc.model != "baseline")].rename(columns={"model": "condition"})
    v = v.assign(value=v.JoySad_y)[["seed", "condition", "value", "n_valid"]]
    b = lc[(lc.model == "baseline") & (lc.iteration == 0)]
    assert b.JoySad_y.nunique() == 1
    base = float(b.JoySad_y.iloc[0])
    summ = seed_summary(v.assign(iteration=1500), ALL_SEEDS, keys=("condition",))
    # cross-checks: seed-level differences reproduce from the plotted values; test means equal mean of diffs
    chk = []
    for _, t in tests.iterrows():
        d = diffs[diffs.contrast == t.contrast].set_index("seed")["diff"]
        rec = {s: float(v[(v.seed == s) & (v.condition == t.A)].value.iloc[0] -
                        v[(v.seed == s) & (v.condition == t.B)].value.iloc[0]) for s in ALL_SEEDS}
        chk.append(dict(contrast=t.contrast, max_abs_diff_seed_level=max(abs(d[s] - rec[s]) for s in ALL_SEEDS),
                        test_mean=t["mean"], mean_of_diffs=d.mean(), n=int(t.n), holm_p=t.holm_p,
                        family_size=int(t.family_size)))
    chk = pd.DataFrame(chk)
    assert (chk.max_abs_diff_seed_level < 1e-9).all() and ((chk.test_mean - chk.mean_of_diffs).abs() < 1e-9).all()
    chk.to_csv(DATA_DIR / "figS09_crosscheck.csv", index=False, float_format="%.10f")
    v.assign(source=rel(EXP / "wat_learning_curves.csv")).to_csv(DATA_DIR / "figS09a_seed_values.csv", index=False,
                                                                  float_format="%.6f")
    summ.to_csv(DATA_DIR / "figS09a_summary_s1_s5.csv", index=False, float_format="%.6f")
    tests.assign(source=rel(EXP / "tests_all_s1_s5.csv")).to_csv(DATA_DIR / "figS09b_tests.csv", index=False,
                                                                  float_format="%.10f")
    diffs.assign(source=rel(EXP / "differences_all_s1_s5.csv")).to_csv(DATA_DIR / "figS09b_seed_differences.csv",
                                                                        index=False, float_format="%.10f")

    apply_style(12)
    W, H = 7.4, 8.1
    fig = plt.figure(figsize=(W, H))
    axs = group_axes(fig, 0.17, 0.985, 1 - 3.0 / H, 1 - 1.0 / H)
    draw_group_row(axs, v, summ, base, (0, 15), ALL_SEEDS)
    axs[0].set_yticks([0, 3, 6, 9, 12, 15])
    axs[0].set_ylabel("Joy \u2212 Sadness\ny difference")
    fig.text(0.01, 1 - 0.45 / H, "A", fontsize=17, fontweight="bold", va="bottom")
    fig.text(0.055, 1 - 0.43 / H, "Joy \u2212 Sadness y at iteration 1500 (s1\u2013s5)", fontsize=13.5,
             va="bottom")
    ax = fig.add_axes([0.30, 1 - 6.6 / H, 0.36, 2.0 / H])
    draw_forest(ax, tests, diffs, (-3, 6), ALL_SEEDS, "Paired difference in Joy \u2212 Sadness y (seed level)",
                stats_fs=11)
    fig.text(0.01, 1 - 4.25 / H, "B", fontsize=17, fontweight="bold", va="bottom")
    fig.text(0.055, 1 - 4.23 / H, "Planned contrasts recomputed with s1\u2013s5 (n = 5)", fontsize=13.5,
             va="bottom")
    rows = [seed_handles(ALL_SEEDS), [sd_handle("Mean ± SD (s1–s5)"), ci_handle("Mean difference, 95% CI"),
                                      base_handle()]]
    for k, handles in enumerate(rows[::-1]):
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
                   bbox_to_anchor=(0.55, k * 0.36 / H), columnspacing=0.9, handlelength=1.6, handletextpad=0.4,
                   fontsize=10)
    save_figure(fig, "figS09_contrasts_all_five_seeds")
    print(chk.round(4).to_string())


def load_sensitivity(seed_set):
    pw = pd.read_csv(HOLM_PW)
    rows, seedrows = [], []
    for crit in CRITERIA:
        for ts, _ in TRIALSETS:
            if ts == "pairwise":
                for a, b in CONTRASTS:
                    c = f"{a} - {b}"
                    r = pw[(pw.seed_set == seed_set) & (pw.criterion == crit) & (pw.contrast == c)].iloc[0]
                    rows.append(dict(criterion=crit, trial_set=ts, contrast=c, A=a, B=b, n=int(r.n_seeds),
                                     mean=r.mean_diff, ci_low=r.ci_low_uncorrected, ci_high=r.ci_high_uncorrected,
                                     p=r.p_uncorrected, holm_p=r.holm_p_family4, holm_source=rel(HOLM_PW),
                                     test_source=r.source_test_file))
                    dfile = EXP / f"differences_sensitivity_{seed_set}_{crit}_pairwise_{a}_{b}.csv"
                    d = pd.read_csv(dfile)
                    for _, s in d.iterrows():
                        seedrows.append(dict(criterion=crit, trial_set=ts, contrast=c, seed=s.seed, diff=s["diff"],
                                             min_trials=int(s.n_trials), source=rel(dfile)))
            else:
                tfile = EXP / f"tests_sensitivity_{seed_set}_{crit}_{ts}.csv"
                dfile = EXP / f"differences_sensitivity_{seed_set}_{crit}_{ts}.csv"
                t, d = pd.read_csv(tfile), pd.read_csv(dfile)
                assert t.holm_applied.all()
                for _, r in t.iterrows():
                    rows.append(dict(criterion=crit, trial_set=ts, contrast=r.contrast, A=r.A, B=r.B, n=int(r.n),
                                     mean=r["mean"], ci_low=r.ci_low, ci_high=r.ci_high, p=r.p, holm_p=r.holm_p,
                                     holm_source=rel(tfile), test_source=rel(tfile)))
                for _, s in d.iterrows():
                    seedrows.append(dict(criterion=crit, trial_set=ts, contrast=s.contrast, seed=s.seed,
                                         diff=s["diff"], min_trials=int(min(s.n_A, s.n_B)), source=rel(dfile)))
    return pd.DataFrame(rows), pd.DataFrame(seedrows)


def fig10(seed_set, seeds, name, title):
    tab, sd = load_sensitivity(seed_set)
    # the relaxed / all-valid row must equal the primary analysis of the same seed set
    prim = pd.read_csv(EXP / ("tests_confirmatory_s2_s5.csv" if seed_set.startswith("conf") else
                              "tests_all_s1_s5.csv")).set_index("contrast")
    pr = tab[(tab.criterion == "relaxed") & (tab.trial_set == "all_valid")].set_index("contrast")
    assert np.allclose(pr["mean"], prim.loc[pr.index, "mean"]) and np.allclose(pr.holm_p, prim.loc[pr.index, "holm_p"])
    small = sd[sd.min_trials < MIN_TRIALS]
    tab.to_csv(DATA_DIR / f"{name}_estimates.csv", index=False, float_format="%.10f")
    sd.to_csv(DATA_DIR / f"{name}_seed_differences.csv", index=False, float_format="%.10f")

    apply_style(10)
    offsets = {s: o for s, o in zip(ALL_SEEDS, [-0.30, -0.22, -0.14, -0.06, 0.02])} if "s1" in seeds else \
        {s: o for s, o in zip(SEEDS, [-0.26, -0.17, -0.08, 0.01])}
    fig, axes = plt.subplots(4, 1, figsize=(6.2, 17.0), gridspec_kw={"hspace": 0.45})
    variants = [(c, ts, tl) for c in CRITERIA for ts, tl in TRIALSETS]
    for ax, (a, b) in zip(axes.flat, CONTRASTS):
        con = f"{a} - {b}"
        ax.axvline(0, zorder=0, **ZERO_STYLE)
        lo, hi = [], []
        for i, (crit, ts, tl) in enumerate(variants):
            r = tab[(tab.criterion == crit) & (tab.trial_set == ts) & (tab.contrast == con)].iloc[0]
            ss = sd[(sd.criterion == crit) & (sd.trial_set == ts) & (sd.contrast == con)]
            for _, s in ss.iterrows():
                if s.seed not in seeds:
                    continue
                if s.seed == "s1":
                    ax.scatter(s["diff"], i + offsets["s1"], s=26, facecolors="none", edgecolors="#000000",
                               linewidths=1.0, zorder=3)
                else:
                    ax.scatter(s["diff"], i + offsets[s.seed], s=26, color=SEED_COLOR[s.seed], edgecolors="white",
                               linewidths=0.4, zorder=3)
                lo.append(s["diff"])
                hi.append(s["diff"])
            y = i + 0.2
            ax.plot([r.ci_low, r.ci_high], [y, y], color=MEAN_COLOR, lw=2.0, solid_capstyle="butt", zorder=4)
            ax.plot(r["mean"], y, marker="D", ms=6.5, color=MEAN_COLOR, mec="white", mew=0.7, lw=0, zorder=5)
            lo.append(r.ci_low)
            hi.append(r.ci_high)
            flag = ss[ss.min_trials < MIN_TRIALS]
            txt = f"{fmt(r['mean'])} [{fmt(r.ci_low)}, {fmt(r.ci_high)}]  p = {fmt_p(r.holm_p)}"
            if len(flag):
                txt += "  \u2020" + ", ".join(f"{s.seed}: {int(s.min_trials)}" for _, s in flag.iterrows())
            ax.text(1.02, i, txt, transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=8.6,
                    fontweight="bold" if (crit, ts) == ("relaxed", "all_valid") else "normal")
            if i % 3 == 2 and i < len(variants) - 1:
                ax.axhline(i + 0.5, color="#DDDDDD", lw=0.8, zorder=0)
        ax.set_yticks(range(len(variants)))
        ax.set_yticklabels([f"{crit.capitalize()} · {tl}" for crit, _, tl in variants], fontsize=9)
        ax.get_yticklabels()[0].set_fontweight("bold")
        ax.set_ylim(len(variants) - 0.4, -0.6)
        m = max(abs(min(lo)), abs(max(hi)))
        ax.set_xlim(min(-1.0, min(lo) - 0.5), max(hi) + 0.5)
        ax.set_xlabel("Paired difference in Joy \u2212 Sadness y")
        ax.set_title(f"{LABEL[a]} \u2212 {LABEL[b]}", fontweight="bold", fontsize=11, loc="left")
        ax.text(1.02, 1.01, "Mean [95% CI]  Holm p", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.6,
                fontweight="bold")
        ax.tick_params(axis="y", length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    fig.suptitle(title, fontsize=12, y=0.925, x=0.75)
    h = seed_handles(seeds) + [ci_handle("Mean difference, 95% CI")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.75, 0.035), fontsize=9.5)
    fig.text(0.75, 0.025, f"\u2020 seeds with fewer than {MIN_TRIALS} valid trials in the contrast (seed: trials).\n"
             "Holm p: 4 contrasts within each seed set \u00d7 criterion \u00d7 trial set;\npairwise rows use the "
             "supplementary manuscript-stage correction.", ha="center", va="top", fontsize=8.5, color="#333333")
    save_figure(fig, name)
    return tab, small


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    copy_fig8()
    fig9()
    out = []
    for seed_set, seeds, name, title in (
            ("confirmatory_s2_s5", SEEDS, "figS10a_sensitivity_s2_s5",
             "Sensitivity of the planned contrasts, confirmatory seeds s2\u2013s5 (n = 4)"),
            ("all_s1_s5", ALL_SEEDS, "figS10b_sensitivity_s1_s5",
             "Sensitivity of the planned contrasts, all seeds s1\u2013s5 (n = 5)")):
        tab, small = fig10(seed_set, seeds, name, title)
        out.append(small.assign(seed_set=seed_set))
    small = pd.concat(out)
    small.to_csv(DATA_DIR / "figS10_small_trial_seeds.csv", index=False)
    print(small.to_string())


if __name__ == "__main__":
    main()
