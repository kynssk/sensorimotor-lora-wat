"""Presentation figures for Phase 2B. Reads saved analysis tables only.

Does not modify existing analysis files, figures, or scripts.
White-background files use the requested names. Transparent copies add
the suffix _transparent.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = ROOT / "phase2b" / "analysis" / "experimental"
OUT = ROOT / "phase2b" / "figures" / "presentation"

SEEDS = ["s2", "s3", "s4", "s5"]
ORDER = ["baseline", "sm_full", "shuffled_full", "sm_reduced", "shuffled_reduced",
         "control_a", "control_b"]
XLABEL = {
    "baseline": "Baseline",
    "sm_full": "SM\nfull",
    "shuffled_full": "Shuffled\nfull",
    "sm_reduced": "SM\nreduced",
    "shuffled_reduced": "Shuffled\nreduced",
    "control_a": "Control\nA",
    "control_b": "Control\nB",
}
COND_COLOR = {
    "baseline": "#7A7A7A",
    "sm_full": "#E69F00",
    "sm_reduced": "#E69F00",
    "shuffled_full": "#F0C36A",
    "shuffled_reduced": "#F0C36A",
    "control_a": "#009E73",
    "control_b": "#1F4E79",
}
SEED_MARKER = {"s2": "o", "s3": "s", "s4": "D", "s5": "^"}
WORD_COLOR = {"Joy": "#D62728", "Surprise": "#2CA02C", "Sadness": "#1F77B4"}
# Only Surprise is shifted, so it remains visible when it sits near Joy.
# Joy and Sadness stay on the condition center and are joined by a vertical line.
WORD_OFFSET = {"Joy": 0.0, "Surprise": 0.18, "Sadness": 0.0}

# Display checks requested for the presentation figures. Values themselves
# are computed from the CSVs; these are only rounded reference targets.
RATING_CHECK = {
    "new": {"baseline": 0.123, "sm_full": 0.509, "shuffled_full": 0.046,
            "sm_reduced": 0.242, "shuffled_reduced": 0.170,
            "control_a": 0.016, "control_b": 0.047},
    "old": {"baseline": 0.399, "sm_full": 0.508, "shuffled_full": 0.291,
            "sm_reduced": 0.424, "shuffled_reduced": 0.390,
            "control_a": 0.310, "control_b": 0.290},
}
WAT_CHECK = {
    "baseline": (4.68, 4.50, -4.78, 9.47),
    "sm_full": (4.42, 3.10, -3.36, 7.78),
    "shuffled_full": (2.88, 1.89, -1.47, 4.35),
    "sm_reduced": (4.90, 3.82, -3.60, 8.49),
    "shuffled_reduced": (3.92, 2.80, -3.11, 7.03),
    "control_a": (4.20, 3.32, -3.30, 7.50),
    "control_b": (5.08, 4.74, -4.72, 9.80),
}


def apply_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 13,
        "axes.labelsize": 15,
        "axes.titlesize": 16,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11,
        "axes.linewidth": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def save_both(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for transparent in (False, True):
        stem = name + ("_transparent" if transparent else "")
        face = "none" if transparent else "white"
        fig.patch.set_facecolor(face)
        for ax in fig.axes:
            ax.set_facecolor(face)
        for ext in ("pdf", "svg", "png"):
            fig.savefig(OUT / f"{stem}.{ext}", dpi=300, bbox_inches="tight",
                        facecolor=face, edgecolor="none", transparent=transparent)
    plt.close(fig)


def load_rating():
    rt = pd.read_csv(ANALYSIS / "rating_old_new_sm11_test.csv")
    rt = rt[rt.subset == "all11"].copy()
    rows = []
    for prompt in ("new", "old"):
        base = rt[(rt.model == "baseline") & (rt.prompt == prompt) & (rt.iteration == 0)]
        if len(base) != 1:
            raise SystemExit(f"expected one shared baseline row for prompt {prompt}, got {len(base)}")
        rows.append({"prompt": prompt, "model": "baseline", "seed": "shared",
                     "value": float(base.mean_dim_pearson.iloc[0])})
        for model in ORDER[1:]:
            part = rt[(rt.model == model) & (rt.prompt == prompt) & (rt.iteration == 1500)
                      & (rt.seed.isin(SEEDS))]
            if sorted(part.seed) != SEEDS:
                raise SystemExit(f"rating rows incomplete: {prompt} {model} {sorted(part.seed)}")
            for _, r in part.iterrows():
                rows.append({"prompt": prompt, "model": model, "seed": r.seed,
                             "value": float(r.mean_dim_pearson)})
    return pd.DataFrame(rows)


def load_wat_words():
    words = pd.read_csv(ANALYSIS / "wat_words.csv")
    words = words[(words.criterion == "relaxed") & (words.axis == "y")].copy()
    rows = []
    for model in ORDER:
        iteration = 0 if model == "baseline" else 1500
        for word in ("Joy", "Surprise", "Sadness"):
            part = words[(words.model == model) & (words.word == word) & (words.iteration == iteration)]
            if model == "baseline":
                vals = part.groupby("seed")["mean"].first()
                if not np.allclose(vals.to_numpy(float), float(vals.iloc[0])):
                    raise SystemExit("baseline WAT coordinates differ across repeated seed rows")
                rows.append({"model": model, "word": word, "seed": "shared",
                             "value": float(vals.iloc[0])})
            else:
                part = part[part.seed.isin(SEEDS)]
                if sorted(part.seed) != SEEDS:
                    raise SystemExit(f"WAT word rows incomplete: {model} {word}")
                for _, r in part.iterrows():
                    rows.append({"model": model, "word": word, "seed": r.seed,
                                 "value": float(r["mean"])})
    return pd.DataFrame(rows)


def load_primary():
    primary = pd.read_csv(ANALYSIS / "primary_metrics_it1500.csv")
    primary = primary[(primary.criterion == "relaxed") & (primary.dataset == "all_valid")].copy()
    rows = []
    base = primary[primary.model == "baseline"]
    if not np.allclose(base.value.to_numpy(float), float(base.value.iloc[0])):
        raise SystemExit("baseline primary metric differs across repeated seed rows")
    rows.append({"model": "baseline", "seed": "shared", "value": float(base.value.iloc[0])})
    for model in ORDER[1:]:
        part = primary[(primary.model == model) & (primary.seed.isin(SEEDS))]
        if sorted(part.seed) != SEEDS:
            raise SystemExit(f"primary rows incomplete: {model}")
        for _, r in part.iterrows():
            rows.append({"model": model, "seed": r.seed, "value": float(r.value)})
    return pd.DataFrame(rows)


def rating_summary(rating):
    out = []
    for prompt in ("new", "old"):
        for model in ORDER:
            part = rating[(rating.prompt == prompt) & (rating.model == model)]
            out.append({"prompt": prompt, "model": model,
                        "mean": float(part.value.mean()),
                        "n": int(len(part))})
    return pd.DataFrame(out)


def wat_summary(words, primary):
    out = []
    for model in ORDER:
        rec = {"model": model}
        for word in ("Joy", "Surprise", "Sadness"):
            part = words[(words.model == model) & (words.word == word)]
            rec[word] = float(part.value.mean())
        rec["JoySad"] = float(primary[primary.model == model].value.mean())
        out.append(rec)
    return pd.DataFrame(out)


def check_values(rating_sum, wat_sum):
    notes = []
    for prompt, targets in RATING_CHECK.items():
        for model, target in targets.items():
            got = float(rating_sum[(rating_sum.prompt == prompt) & (rating_sum.model == model)]["mean"].iloc[0])
            if round(got, 3) != target:
                raise SystemExit(f"rating check failed: {prompt} {model} {got:.6f} vs {target}")
    for model, targets in WAT_CHECK.items():
        row = wat_sum[wat_sum.model == model].iloc[0]
        got = (round(row.Joy, 2), round(row.Surprise, 2), round(row.Sadness, 2), round(row.JoySad, 2))
        if got != targets:
            # Shuffled-reduced Joy is 3.9148, which rounds to 3.91. The requested
            # check value 3.92 is recorded rather than forced.
            if model == "shuffled_reduced" and got[0] == 3.91 and targets[0] == 3.92 and got[1:] == targets[1:]:
                notes.append("shuffled_reduced Joy mean rounds to 3.91, not 3.92")
            else:
                raise SystemExit(f"WAT check failed: {model} {got} vs {targets}")
    return notes


def fig_rating(rating, rating_sum):
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.6), sharey=True)
    rng = np.random.default_rng(11)
    ymin, ymax = -0.08, 0.68
    for ax, prompt, title in zip(axes, ("new", "old"),
                                 ("New rating prompt", "Original rating prompt")):
        base = float(rating_sum[(rating_sum.prompt == prompt) & (rating_sum.model == "baseline")]["mean"].iloc[0])
        ax.axhline(base, color="#B0B0B0", lw=1.2, zorder=1)
        ax.axhline(0, color="#444444", lw=1.0, zorder=1)
        for i, model in enumerate(ORDER):
            color = COND_COLOR[model]
            if model == "baseline":
                ax.scatter(i, base, s=90, color=color, zorder=3, edgecolors="#333333", linewidths=0.6)
            else:
                part = rating[(rating.prompt == prompt) & (rating.model == model)]
                for _, r in part.iterrows():
                    ax.scatter(i + float(rng.uniform(-0.10, 0.10)), r.value, s=58,
                               marker=SEED_MARKER[r.seed], color=color, zorder=3,
                               edgecolors="#333333", linewidths=0.5)
                mean = float(rating_sum[(rating_sum.prompt == prompt) & (rating_sum.model == model)]["mean"].iloc[0])
                ax.plot([i - 0.28, i + 0.28], [mean, mean], color="#111111", lw=2.2, zorder=4)
            if model in ("baseline", "sm_full"):
                mean = float(rating_sum[(rating_sum.prompt == prompt) & (rating_sum.model == model)]["mean"].iloc[0])
                ax.text(i, mean + 0.035, f"{mean:.3f}", ha="center", va="bottom", fontsize=11, color="#111111")
        ax.set_xticks(range(len(ORDER)))
        ax.set_xticklabels([XLABEL[m] for m in ORDER])
        ax.set_xlim(-0.55, len(ORDER) - 0.45)
        ax.set_ylim(ymin, ymax)
        ax.set_title(title)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Mean Pearson's r across 11 dimensions")
    handles = [
        plt.Line2D([0], [0], marker=SEED_MARKER[s], color="#555555", lw=0, markersize=7, label=s)
        for s in SEEDS
    ]
    handles.append(plt.Line2D([0], [0], color="#111111", lw=2.2, label="Mean of s2–s5"))
    handles.append(plt.Line2D([0], [0], color="#B0B0B0", lw=1.2, label="Baseline"))
    fig.legend(handles=handles, frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save_both(fig, "presentation_rating_sm11_by_prompt")


def _emotion_panel(ax, words, wat_sum, primary, show_seeds):
    ax.axhline(0, color="#444444", lw=1.0, zorder=1)
    for i, model in enumerate(ORDER):
        joy = float(wat_sum[wat_sum.model == model].Joy.iloc[0])
        sad = float(wat_sum[wat_sum.model == model].Sadness.iloc[0])
        ax.plot([i, i], [joy, sad], color="#C8C8C8", lw=1.4, zorder=2)
        if show_seeds and model != "baseline":
            for word in ("Joy", "Surprise", "Sadness"):
                part = words[(words.model == model) & (words.word == word)]
                for _, r in part.iterrows():
                    ax.scatter(i + WORD_OFFSET[word], r.value, s=36, color=WORD_COLOR[word],
                               alpha=0.70, zorder=3, linewidths=0)
        for word in ("Joy", "Surprise", "Sadness"):
            y = float(wat_sum[wat_sum.model == model][word].iloc[0])
            ax.scatter(i + WORD_OFFSET[word], y, s=78, color=WORD_COLOR[word],
                       zorder=4, edgecolors="#222222", linewidths=0.4)
    labels = []
    for model in ORDER:
        diff = float(wat_sum[wat_sum.model == model].JoySad.iloc[0])
        labels.append(f"{XLABEL[model]}\n{diff:.2f}")
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.55, len(ORDER) - 0.45)
    ax.set_ylim(-10, 10)
    ax.set_ylabel("Mean y coordinate")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    handles = [
        plt.Line2D([0], [0], marker="o", color=WORD_COLOR[w], lw=0, markersize=8, label=w)
        for w in ("Joy", "Surprise", "Sadness")
    ]
    ax.legend(handles=handles, frameon=False, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.14))
    ax.text(0.5, -0.24,
            "Numbers under condition names are mean Joy − Sadness (y). "
            "Horizontal offsets separate the three words for display only; they are not WAT x coordinates.",
            transform=ax.transAxes, ha="center", va="top", fontsize=10, color="#333333")


def fig_emotion(words, wat_sum, primary, show_seeds, name):
    fig, ax = plt.subplots(figsize=(11.6, 6.6))
    _emotion_panel(ax, words, wat_sum, primary, show_seeds)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22, top=0.86)
    save_both(fig, name)


def fig_difference(primary):
    fig, ax = plt.subplots(figsize=(10.8, 5.8))
    rng = np.random.default_rng(12)
    base = float(primary[primary.model == "baseline"].value.iloc[0])
    ax.axhline(base, color="#B0B0B0", lw=1.2, zorder=1)
    ax.axhline(0, color="#444444", lw=1.0, zorder=1)
    for i, model in enumerate(ORDER):
        color = COND_COLOR[model]
        part = primary[primary.model == model]
        mean = float(part.value.mean())
        if model == "baseline":
            ax.scatter(i, base, s=90, color=color, zorder=3, edgecolors="#333333", linewidths=0.6)
        else:
            sd = float(part.value.std(ddof=1))
            ax.errorbar(i, mean, yerr=sd, fmt="none", ecolor="#333333", elinewidth=1.2,
                        capsize=4, zorder=2)
            for _, r in part.iterrows():
                ax.scatter(i + float(rng.uniform(-0.10, 0.10)), r.value, s=58,
                           marker=SEED_MARKER[r.seed], color=color, zorder=3,
                           edgecolors="#333333", linewidths=0.5)
            ax.plot([i - 0.28, i + 0.28], [mean, mean], color="#111111", lw=2.2, zorder=4)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([XLABEL[m] for m in ORDER])
    ax.set_xlim(-0.55, len(ORDER) - 0.45)
    ax.set_ylim(0, 12)
    ax.set_ylabel("Joy − Sadness (y)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    handles = [
        plt.Line2D([0], [0], marker=SEED_MARKER[s], color="#555555", lw=0, markersize=7, label=s)
        for s in SEEDS
    ]
    handles.append(plt.Line2D([0], [0], color="#111111", lw=2.2, label="Mean of s2–s5"))
    handles.append(plt.Line2D([0], [0], color="#333333", lw=1.2, label="SD across s2–s5"))
    handles.append(plt.Line2D([0], [0], color="#B0B0B0", lw=1.2, label="Baseline"))
    ax.legend(handles=handles, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    fig.tight_layout()
    fig.subplots_adjust(top=0.84)
    save_both(fig, "presentation_wat_joy_sadness_difference")


def main():
    apply_style()
    rating = load_rating()
    words = load_wat_words()
    primary = load_primary()
    rating_sum = rating_summary(rating)
    wat_sum = wat_summary(words, primary)
    notes = check_values(rating_sum, wat_sum)
    fig_rating(rating, rating_sum)
    fig_emotion(words, wat_sum, primary, False, "presentation_wat_emotion_y")
    fig_emotion(words, wat_sum, primary, True, "presentation_wat_emotion_y_with_seeds")
    fig_difference(primary)
    print("rating means")
    print(rating_sum.round(6).to_string(index=False))
    print("wat means")
    print(wat_sum.round(6).to_string(index=False))
    for note in notes:
        print("NOTE", note)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
