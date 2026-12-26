"""Phase 2B experimental figures. English labels. PDF, SVG, and PNG.

s1 is an open marker and a dashed line. s2–s5 are filled markers.
Fixture figures are not written here.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from p2b_common import CONDITIONS, NEW_SEEDS, P2B

SEED_COLOR = {"s1": "#000000", "s2": "#0072B2", "s3": "#D55E00", "s4": "#009E73", "s5": "#CC79A7"}
LABEL = {
    "sm_reduced": "SM reduced", "shuffled_reduced": "Shuffled reduced",
    "control_a": "Control A", "control_b": "Control B",
    "sm_full": "SM full", "shuffled_full": "Shuffled full", "baseline": "Baseline",
}
OUT = P2B / "figures" / "main"
ROOT = P2B / "analysis" / "experimental"


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    for ext in ("pdf", "svg", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def style(seed):
    if seed == "s1":
        return {"marker": "o", "mfc": "none", "mec": "#000000", "color": "#000000", "ls": "--", "lw": 1.1}
    return {"marker": "o", "mfc": SEED_COLOR[seed], "mec": SEED_COLOR[seed], "color": SEED_COLOR[seed],
            "ls": "-", "lw": 1.1}


def legend(ax, mean_label="mean of s2–s5", seeds=None):
    handles = []
    for seed in (seeds or (["s1"] + NEW_SEEDS)):
        st = style(seed)
        handles.append(plt.Line2D([0], [0], marker=st["marker"], color=st["color"], mfc=st["mfc"],
                                  mec=st["mec"], lw=0, label=("s1 (exploratory)" if seed == "s1" else seed)))
    handles.append(plt.Line2D([0], [0], color="#444444", lw=2.0, label=mean_label))
    ax.legend(handles=handles, frameon=False, fontsize=7, loc="best")


def contrast_limits():
    diffs = pd.read_csv(ROOT / "primary_differences.csv")
    tests = pd.concat([
        pd.read_csv(ROOT / "tests_confirmatory_s2_s5.csv"),
        pd.read_csv(ROOT / "tests_all_s1_s5.csv"),
    ], ignore_index=True)
    vals = np.concatenate([
        diffs["diff"].to_numpy(float),
        tests["ci_low"].to_numpy(float),
        tests["ci_high"].to_numpy(float),
        [0.0],
    ])
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    pad = 0.08 * (hi - lo)
    return lo - pad, hi + pad


def fig_contrasts(family, title, name, ylim):
    diffs = pd.read_csv(ROOT / "primary_differences.csv")
    tests = pd.read_csv(ROOT / f"tests_{family}.csv")
    seeds = NEW_SEEDS if family.startswith("confirmatory") else ["s1"] + NEW_SEEDS
    diffs = diffs[diffs.seed.isin(seeds)]
    labels = list(dict.fromkeys(diffs.contrast))
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    rng = np.random.default_rng(1)
    for i, label in enumerate(labels):
        part = diffs[diffs.contrast == label]
        for _, r in part.iterrows():
            st = style(r.seed)
            ax.scatter(i + float(rng.uniform(-0.08, 0.08)), r["diff"], s=42,
                       facecolors=st["mfc"], edgecolors=st["mec"], linewidths=1.3, zorder=3)
        row = tests[tests.contrast == label].iloc[0]
        ax.plot([i - 0.25, i + 0.25], [row["mean"], row["mean"]], color="#222222", lw=1.6)
        ax.plot([i, i], [row["ci_low"], row["ci_high"]], color="#222222", lw=1.2)
    ax.axhline(0, color="#888888", lw=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([c.replace(" - ", "\n− ").replace("_", " ") for c in labels], fontsize=8)
    ax.set_ylabel("Joy − Sadness y difference")
    ax.set_ylim(*ylim)
    ax.set_title(title)
    legend(ax, mean_label="seed mean and 95% CI", seeds=seeds)
    save(fig, name)


def fig_curves():
    curve = pd.read_csv(ROOT / "wat_learning_curves.csv")
    curve = curve[curve.criterion == "relaxed"]
    metrics = [("JoySad_y", "Joy − Sadness y"), ("JoySur_y", "Joy − Surprise y"),
               ("Joy_y", "Joy y"), ("Surprise_y", "Surprise y"), ("Sadness_y", "Sadness y")]
    # Share limits within figures that are meant to be compared.
    groups = {
        "JoySad_y": ["JoySad_y", "JoySur_y"],
        "JoySur_y": ["JoySad_y", "JoySur_y"],
        "Joy_y": ["Joy_y", "Surprise_y"],
        "Surprise_y": ["Joy_y", "Surprise_y"],
        "Sadness_y": ["Sadness_y"],
    }
    limits = {}
    trained = curve[curve.model != "baseline"]
    for col, members in groups.items():
        vals = trained[members].to_numpy(float)
        lo, hi = np.nanmin(vals), np.nanmax(vals)
        pad = 0.08 * (hi - lo)
        limits[col] = (lo - pad, hi + pad)
    for col, ylab in metrics:
        lo, hi = limits[col]
        fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2), sharex=True, sharey=True)
        for ax, cond in zip(axes.ravel(), CONDITIONS):
            new = curve[(curve.seed.isin(NEW_SEEDS)) & (curve.model == cond)]
            stats = new.groupby("iteration")[col].agg(["mean", "std"])
            ax.fill_between(stats.index, stats["mean"] - stats["std"], stats["mean"] + stats["std"],
                            color="#bbbbbb", alpha=0.35, linewidth=0)
            for seed in ["s1"] + NEW_SEEDS:
                d = curve[(curve.seed == seed) & (curve.model == cond)].sort_values("iteration")
                st = style(seed)
                ax.plot(d.iteration, d[col], marker=st["marker"], mfc=st["mfc"], mec=st["mec"],
                        color=st["color"], ls=st["ls"], lw=st["lw"])
            ax.plot(stats.index, stats["mean"], color="#444444", lw=2.0)
            base = curve[(curve.model == "baseline") & (curve.seed == "s1")][col]
            if len(base):
                ax.axhline(float(base.iloc[0]), color="#bbbbbb", lw=0.8, ls=":")
            ax.set_title(LABEL[cond], fontsize=9)
            ax.set_ylim(lo, hi)
        for ax in axes[1]:
            ax.set_xlabel("Iteration")
        axes[0, 0].set_ylabel(ylab)
        axes[1, 0].set_ylabel(ylab)
        legend(axes[0, 2], mean_label="mean ± SD of s2–s5")
        fig.suptitle(ylab + " (relaxed)", fontsize=11)
        fig.tight_layout()
        save(fig, "curve_" + col)


def fig_words():
    words = pd.read_csv(ROOT / "wat_words.csv")
    words = words[(words.criterion == "relaxed") & (words.axis == "y")]
    words = words[((words.model == "baseline") & (words.iteration == 0)) |
                  ((words.model != "baseline") & (words.iteration == 1500))]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.2), sharey=True)
    rng = np.random.default_rng(5)
    for ax, word in zip(axes, ["Joy", "Surprise", "Sadness"]):
        for i, cond in enumerate(CONDITIONS):
            for seed in ["s1"] + NEW_SEEDS:
                row = words[(words.seed == seed) & (words.model == cond) & (words.word == word)].iloc[0]
                st = style(seed)
                ax.scatter(i + float(rng.uniform(-0.08, 0.08)), row["mean"], s=40,
                           facecolors=st["mfc"], edgecolors=st["mec"], linewidths=1.2, zorder=3)
            mean = words[(words.seed.isin(NEW_SEEDS)) & (words.model == cond) & (words.word == word)]["mean"].mean()
            ax.plot([i - 0.22, i + 0.22], [mean, mean], color="#444444", lw=2)
        base = words[(words.model == "baseline") & (words.word == word)]["mean"].iloc[0]
        ax.axhline(float(base), color="#bbbbbb", lw=0.8, ls=":")
        ax.set_xticks(range(len(CONDITIONS)))
        ax.set_xticklabels([LABEL[c] for c in CONDITIONS], rotation=25, ha="right", fontsize=7)
        ax.set_title(word)
    axes[0].set_ylabel("Mean y coordinate")
    legend(axes[2])
    fig.suptitle("Emotion-word y at iteration 1500 (relaxed)", fontsize=11)
    fig.tight_layout()
    save(fig, "emotion_y_it1500")


def fig_pattern():
    pat = pd.read_csv(ROOT / "wat_pattern.csv")
    pat = pat[(pat.criterion == "relaxed") & (pat.iteration == 1500)]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), sharey=True)
    rng = np.random.default_rng(6)
    for ax, col, title in zip(axes, ["delta_Joy_y", "delta_Sadness_y"],
                              ["Joy y change from baseline", "Sadness y change from baseline"]):
        for i, cond in enumerate(CONDITIONS):
            for seed in ["s1"] + NEW_SEEDS:
                row = pat[(pat.seed == seed) & (pat.model == cond)].iloc[0]
                st = style(seed)
                ax.scatter(i + float(rng.uniform(-0.08, 0.08)), row[col], s=40,
                           facecolors=st["mfc"], edgecolors=st["mec"], linewidths=1.2, zorder=3)
            mean = pat[(pat.seed.isin(NEW_SEEDS)) & (pat.model == cond)][col].mean()
            ax.plot([i - 0.22, i + 0.22], [mean, mean], color="#444444", lw=2)
        ax.axhline(0, color="#888888", lw=0.7)
        ax.set_xticks(range(len(CONDITIONS)))
        ax.set_xticklabels([LABEL[c] for c in CONDITIONS], rotation=25, ha="right", fontsize=7)
        ax.set_title(title)
    axes[0].set_ylabel("Change in mean y")
    legend(axes[1])
    fig.tight_layout()
    save(fig, "pattern_joy_sadness_it1500")


def fig_spatial():
    sp = pd.read_csv(ROOT / "wat_spatial.csv")
    sp = sp[sp.criterion == "relaxed"]
    sp = sp[((sp.model == "baseline") & (sp.iteration == 0)) |
            ((sp.model != "baseline") & (sp.iteration == 1500))]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    rng = np.random.default_rng(7)
    for i, cond in enumerate(CONDITIONS):
        for seed in ["s1"] + NEW_SEEDS:
            row = sp[(sp.seed == seed) & (sp.model == cond)].iloc[0]
            st = style(seed)
            ax.scatter(i + float(rng.uniform(-0.08, 0.08)), row.mean_pairwise_euclid, s=42,
                       facecolors=st["mfc"], edgecolors=st["mec"], linewidths=1.3, zorder=3)
        mean = sp[(sp.seed.isin(NEW_SEEDS)) & (sp.model == cond)].mean_pairwise_euclid.mean()
        ax.plot([i - 0.22, i + 0.22], [mean, mean], color="#444444", lw=2)
    base = sp[sp.model == "baseline"].mean_pairwise_euclid.iloc[0]
    ax.axhline(float(base), color="#bbbbbb", lw=0.8, ls=":")
    ax.set_xticks(range(len(CONDITIONS)))
    ax.set_xticklabels([LABEL[c] for c in CONDITIONS], fontsize=8)
    ax.set_ylabel("Mean pairwise Euclidean distance")
    ax.set_title("Spatial spread at iteration 1500 (relaxed)")
    legend(ax)
    save(fig, "spatial_spread_it1500")


def fig_surprise():
    rel = pd.read_csv(ROOT / "wat_relative.csv")
    rel = rel[(rel.criterion == "relaxed") & (rel.threshold == 0.01) & (rel.iteration == 1500)]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), sharey=True)
    rng = np.random.default_rng(2)
    for ax, col, title in zip(axes, ["R_y_from_mean_coords", "R_y_trial_median"],
                              ["R_y from mean coordinates", "Trial median R_y"]):
        for i, cond in enumerate(CONDITIONS):
            for seed in ["s1"] + NEW_SEEDS:
                row = rel[(rel.seed == seed) & (rel.model == cond)].iloc[0]
                st = style(seed)
                ax.scatter(i + float(rng.uniform(-0.08, 0.08)), row[col], s=42,
                           facecolors=st["mfc"], edgecolors=st["mec"], linewidths=1.3, zorder=3)
            mean = rel[(rel.seed.isin(NEW_SEEDS)) & (rel.model == cond)][col].mean()
            ax.plot([i - 0.22, i + 0.22], [mean, mean], color="#444444", lw=2)
        ax.axhline(0.5, color="#bbbbbb", lw=0.8, ls=":")
        ax.set_xticks(range(len(CONDITIONS)))
        ax.set_xticklabels([LABEL[c] for c in CONDITIONS], rotation=25, ha="right", fontsize=7)
        ax.set_title(title)
        ax.set_ylim(0.35, 1.25)
    axes[0].set_ylabel("Relative height R_y")
    legend(axes[1])
    fig.suptitle("Surprise relative position at iteration 1500", fontsize=11)
    fig.tight_layout()
    save(fig, "surprise_Ry_it1500")


def fig_rating():
    rt = pd.read_csv(ROOT / "rating_old_new_sm11_test.csv")
    rt = rt[(rt.subset == "unsel7") & (rt.iteration == 1500)]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), sharey=True)
    rng = np.random.default_rng(3)
    for ax, prompt, title in zip(axes, ["new", "old"], ["New rating prompt", "Old rating prompt"]):
        for i, cond in enumerate(CONDITIONS):
            for seed in ["s1"] + NEW_SEEDS:
                row = rt[(rt.seed == seed) & (rt.model == cond) & (rt.prompt == prompt)].iloc[0]
                st = style(seed)
                ax.scatter(i + float(rng.uniform(-0.08, 0.08)), row.mean_dim_pearson, s=40,
                           facecolors=st["mfc"], edgecolors=st["mec"], linewidths=1.2, zorder=3)
            mean = rt[(rt.seed.isin(NEW_SEEDS)) & (rt.model == cond) & (rt.prompt == prompt)].mean_dim_pearson.mean()
            ax.plot([i - 0.22, i + 0.22], [mean, mean], color="#444444", lw=2)
        ax.set_xticks(range(len(CONDITIONS)))
        ax.set_xticklabels([LABEL[c] for c in CONDITIONS], rotation=25, ha="right", fontsize=7)
        ax.set_title(title)
        ax.axhline(0, color="#888888", lw=0.7)
    axes[0].set_ylabel("Unselected 7 dimensions: mean Pearson r")
    legend(axes[1])
    fig.tight_layout()
    save(fig, "rating_unsel7_it1500")


def fig_if():
    rows = []
    for seed in ["s1"] + NEW_SEEDS:
        S = pd.read_csv(P2B / "analysis" / seed / "if" / "summary.csv")
        S = S[(S.type == "all") & (S.iteration == 1500)].copy()
        S["seed"] = seed
        rows.append(S)
    IF = pd.concat(rows, ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), sharey=True)
    rng = np.random.default_rng(4)
    for ax, col, title in zip(axes, ["relaxed_correct", "strict_correct"], ["Relaxed accuracy", "Strict accuracy"]):
        for i, cond in enumerate(CONDITIONS):
            for seed in ["s1"] + NEW_SEEDS:
                row = IF[(IF.seed == seed) & (IF.model == cond)].iloc[0]
                st = style(seed)
                ax.scatter(i + float(rng.uniform(-0.08, 0.08)), row[col], s=40,
                           facecolors=st["mfc"], edgecolors=st["mec"], linewidths=1.2)
            mean = IF[(IF.seed.isin(NEW_SEEDS)) & (IF.model == cond)][col].mean()
            ax.plot([i - 0.22, i + 0.22], [mean, mean], color="#444444", lw=2)
        ax.set_xticks(range(len(CONDITIONS)))
        ax.set_xticklabels([LABEL[c] for c in CONDITIONS], rotation=25, ha="right", fontsize=7)
        ax.set_title(title)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("Instruction-following accuracy")
    legend(axes[1])
    fig.tight_layout()
    save(fig, "if_accuracy_it1500")


def fig_validity():
    V = pd.read_csv(ROOT / "wat_validity.csv")
    V = V[(V.iteration == 1500) & (V.model != "baseline")]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.2), sharey=True)
    rng = np.random.default_rng(8)
    for ax, crit in zip(axes, ["relaxed", "normal", "strict"]):
        part = V[V.criterion == crit]
        for i, cond in enumerate(CONDITIONS):
            for seed in ["s1"] + NEW_SEEDS:
                row = part[(part.seed == seed) & (part.model == cond)].iloc[0]
                st = style(seed)
                ax.scatter(i + float(rng.uniform(-0.08, 0.08)), row.valid_rate, s=40,
                           facecolors=st["mfc"], edgecolors=st["mec"], linewidths=1.2, zorder=3)
            mean = part[(part.seed.isin(NEW_SEEDS)) & (part.model == cond)].valid_rate.mean()
            ax.plot([i - 0.22, i + 0.22], [mean, mean], color="#444444", lw=2)
        ax.set_xticks(range(len(CONDITIONS)))
        ax.set_xticklabels([LABEL[c] for c in CONDITIONS], rotation=25, ha="right", fontsize=7)
        ax.set_title(crit.capitalize())
        ax.set_ylim(-0.02, 1.05)
    axes[0].set_ylabel("Valid WAT trials / 120")
    legend(axes[2])
    fig.suptitle("WAT valid-response rate at iteration 1500", fontsize=11)
    fig.tight_layout()
    save(fig, "wat_validity_it1500")


def main():
    ylim = contrast_limits()
    fig_contrasts("confirmatory_s2_s5",
                  "Primary contrasts, new seeds s2–s5\nIteration 1500, relaxed, all valid trials",
                  "contrasts_confirmatory_it1500", ylim)
    fig_contrasts("all_s1_s5",
                  "Primary contrasts, all seeds s1–s5\nIteration 1500, relaxed, all valid trials",
                  "contrasts_all_seeds_it1500", ylim)
    fig_curves()
    fig_words()
    fig_pattern()
    fig_spatial()
    fig_surprise()
    fig_rating()
    fig_if()
    fig_validity()
    print("experimental figures written to", OUT)


if __name__ == "__main__":
    main()
