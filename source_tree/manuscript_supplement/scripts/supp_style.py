"""Shared paths and plotting style for the supplementary figures.

Colours, fonts, condition order, labels, seed markers and the Baseline line style are copied from the
approved manuscript Figure 1-6 scripts (manuscript_figures/figure*/scripts/make_figure*.py), so that the
supplementary figures match the main text. Read-only with respect to all existing files.
"""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_supplement")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SUPP = ROOT / "manuscript_supplement"
FIG_DIR = SUPP / "figures"
DATA_DIR = SUPP / "figure_data"
TAB_DIR = SUPP / "tables"
P2A, P2B = ROOT / "phase2a", ROOT / "phase2b"
EXP = P2B / "analysis" / "experimental"

SEEDS = ["s2", "s3", "s4", "s5"]
ALL_SEEDS = ["s1"] + SEEDS
SEED_COLOR = {"s2": "#0072B2", "s3": "#D55E00", "s4": "#009E73", "s5": "#CC79A7"}
MEAN_COLOR = "#222222"
BASELINE_STYLE = {"color": "#333333", "ls": (0, (1.2, 1.6)), "lw": 2.0}
ZERO_STYLE = {"color": "#777777", "lw": 1.2, "ls": "-"}

CONDITIONS = ["sm_reduced", "shuffled_reduced", "sm_full", "shuffled_full", "control_a", "control_b"]
LABEL = {
    "sm_reduced": "SM reduced", "shuffled_reduced": "Shuffled reduced",
    "sm_full": "SM full", "shuffled_full": "Shuffled full",
    "control_a": "Control A", "control_b": "Control B",
}
LABEL2 = {
    "sm_reduced": "SM\nreduced", "shuffled_reduced": "Shuffled\nreduced",
    "sm_full": "SM\nfull", "shuffled_full": "Shuffled\nfull",
    "control_a": "Control A", "control_b": "Control B",
}
# Strip-plot groups (Figures 1-4) and 3 x 2 curve layout (Figure 5).
GROUPS = [
    ("Sensorimotor\n(4 dimensions)", ["sm_reduced", "shuffled_reduced"]),
    ("Sensorimotor\n(11 dimensions)", ["sm_full", "shuffled_full"]),
    ("Control A\n(4 dimensions)", ["control_a"]),
    ("Control B\n(4 dimensions)", ["control_b"]),
]
ROW_GROUPS = [
    ("Sensorimotor (4 dimensions)", ["sm_reduced", "shuffled_reduced"]),
    ("Sensorimotor (11 dimensions)", ["sm_full", "shuffled_full"]),
    ("Control conditions (4 dimensions)", ["control_a", "control_b"]),
]
WIDTHS = [2.35, 2.35, 1.45, 1.45]
GAPS = [0.35, 0.35, 0.55]
SEED_OFFSET = {"s2": -0.21, "s3": -0.11, "s4": -0.01, "s5": 0.09}
SEED_OFFSET_S1 = {"s1": -0.31, "s2": -0.21, "s3": -0.11, "s4": -0.01, "s5": 0.09}
SUMMARY_OFFSET = 0.25
PAIR_TICK_SHIFT = 0.03
CONTRASTS = [("sm_reduced", "shuffled_reduced"), ("sm_reduced", "control_a"),
             ("sm_reduced", "control_b"), ("sm_full", "shuffled_full")]
OWN_PROMPT = {"sm_full": "sm11", "shuffled_full": "sm11", "sm_reduced": "sm4", "shuffled_reduced": "sm4",
              "control_a": "ctrl_a", "control_b": "ctrl_b"}
SM11 = ["Auditory", "Gustatory", "Haptic", "Interoceptive", "Olfactory", "Visual",
        "Foot_leg", "Hand_arm", "Head", "Mouth", "Torso"]
SM4 = ["Gustatory", "Visual", "Head", "Torso"]
DIM_LABEL = {"Foot_leg": "Foot/leg", "Hand_arm": "Hand/arm", "LDT_RT": "LDT RT", "LDT_ACC": "LDT accuracy",
             "NLett": "Letters", "PhonN": "Phon. N", "NMorph": "Morphemes", "Zipf": "Zipf"}


def apply_style(base=12):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": base,
        "axes.labelsize": base + 0.5,
        "axes.titlesize": base,
        "xtick.labelsize": base - 1,
        "ytick.labelsize": base - 1,
        "legend.fontsize": base - 0.5,
        "axes.linewidth": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def save_figure(fig, name):
    out = FIG_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=600 if ext == "png" else 300,
                    bbox_inches="tight", pad_inches=0.06, facecolor="white", edgecolor="none")
    plt.close(fig)


def seed_handles(seeds, line=False):
    h = []
    if "s1" in seeds:
        h.append(plt.Line2D([0], [0], color="#000000", ls="--" if line else "", lw=1.2 if line else 0,
                            marker="o", markerfacecolor="white" if line else "none",
                            markeredgecolor="#000000", markeredgewidth=1.2, markersize=8,
                            label="Seed s1 (exploratory)"))
    for s in SEEDS:
        h.append(plt.Line2D([0], [0], color=SEED_COLOR[s], ls="-" if line else "", lw=1.5 if line else 0,
                            marker="o", markeredgecolor="white", markersize=8, label=f"Seed {s}"))
    return h


def minus(s):
    return s.replace("-", "\u2212")


def fmt(v, nd=2):
    return minus(f"{v:.{nd}f}")


def fmt_p(p):
    if p != p:
        return "n/a"
    if p < 0.001:
        return "<.001"
    return f"{p:.3f}"[1:] if p < 1 else "1.000"


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT))


def group_axes(fig, left, right, bottom, top):
    """Four condition-group axes (widths as in Figures 1-4) sharing the y axis."""
    unit = (right - left) / (sum(WIDTHS) + sum(GAPS))
    axs, x = [], left
    for j, w in enumerate(WIDTHS):
        axs.append(fig.add_axes([x, bottom, w * unit, top - bottom], sharey=axs[0] if axs else None))
        x += w * unit + (GAPS[j] * unit if j < len(GAPS) else 0)
    return axs


def draw_group_row(axes, values, summ, baseline, ylim, seeds, show_titles=True, show_xticks=True,
                   zero_line=True):
    """Strip plot as in Figures 1-4. values: seed, condition, value; summ: condition, mean, sd."""
    offsets = SEED_OFFSET_S1 if "s1" in seeds else SEED_OFFSET
    for ax, (title, conds) in zip(axes, GROUPS):
        if baseline is not None:
            ax.axhline(baseline, zorder=1, **BASELINE_STYLE)
        if zero_line:
            ax.axhline(0, zorder=0, **ZERO_STYLE)
        for i, cond in enumerate(conds):
            for _, r in values[values.condition == cond].iterrows():
                if r.seed not in seeds or r.value != r.value:
                    continue
                if r.seed == "s1":
                    ax.scatter(i + offsets["s1"], r.value, s=58, facecolors="none", edgecolors="#000000",
                               linewidths=1.2, zorder=3)
                else:
                    ax.scatter(i + offsets[r.seed], r.value, s=58, color=SEED_COLOR[r.seed], edgecolors="white",
                               linewidths=0.6, zorder=3)
            srow = summ[summ.condition == cond].iloc[0]
            m, sd, x = srow["mean"], srow["sd"], i + SUMMARY_OFFSET
            ax.errorbar(x, m, yerr=sd, fmt="none", ecolor=MEAN_COLOR, elinewidth=1.6, capsize=4.5, capthick=1.6,
                        zorder=4)
            ax.plot([x - 0.09, x + 0.09], [m, m], color=MEAN_COLOR, lw=2.6, zorder=5, solid_capstyle="butt")
        ax.set_xlim(-0.62 if "s1" in seeds else -0.55, len(conds) - 0.45)
        ax.set_xticks([-PAIR_TICK_SHIFT, 1 + PAIR_TICK_SHIFT] if len(conds) == 2 else range(len(conds)))
        ax.set_xticklabels([LABEL2[c] for c in conds] if show_xticks else [], fontsize=11.5)
        ax.tick_params(axis="x", length=0, pad=6)
        ax.set_ylim(*ylim)
        if show_titles:
            ax.set_title(title, pad=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.spines["left"].set_visible(False)


def sd_handle(label="Mean ± SD"):
    return plt.Line2D([0], [0], color=MEAN_COLOR, lw=1.6, marker="_", markersize=14, markeredgewidth=2.6,
                      label=label)


def ci_handle(label="Mean difference and 95% CI"):
    return plt.Line2D([0], [0], color=MEAN_COLOR, lw=2.4, marker="D", markersize=8, markeredgecolor="white",
                      label=label)


def base_handle():
    return plt.Line2D([0], [0], label="Baseline (no fine-tuning)", **BASELINE_STYLE)


def draw_forest(ax, ctab, cseed, xlim, seeds, xlabel, p_col="holm_p", p_label="Holm p", stats_x=1.03,
                notes=None, show_labels=True, stats_fs=10.5, xticks=None):
    """Forest plot as in Figure 3C. ctab: contrast, A, B, mean, ci_low, ci_high, <p_col>;
    cseed: contrast, seed, diff. notes: optional dict contrast -> extra text line."""
    import matplotlib.transforms as mtransforms
    import numpy as np
    offsets = SEED_OFFSET_S1 if "s1" in seeds else SEED_OFFSET
    ax.axvline(0, zorder=0, **ZERO_STYLE)
    labels = []
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    for i, (_, t) in enumerate(ctab.iterrows()):
        for _, r in cseed[cseed.contrast == t.contrast].iterrows():
            if r.seed not in seeds or r["diff"] != r["diff"]:
                continue
            if r.seed == "s1":
                ax.scatter(r["diff"], i + offsets["s1"], s=50, facecolors="none", edgecolors="#000000",
                           linewidths=1.2, zorder=3)
            else:
                ax.scatter(r["diff"], i + offsets[r.seed], s=50, color=SEED_COLOR[r.seed], edgecolors="white",
                           linewidths=0.6, zorder=3)
        y = i + SUMMARY_OFFSET
        if t["mean"] == t["mean"]:
            ax.plot([t.ci_low, t.ci_high], [y, y], color=MEAN_COLOR, lw=2.4, solid_capstyle="butt", zorder=4)
            ax.plot(t["mean"], y, marker="D", ms=8, color=MEAN_COLOR, mec="white", mew=0.8, lw=0, zorder=5)
        labels.append(f"{LABEL[t.A]} \u2212\n{LABEL[t.B]}")
        txt = f"{fmt(t['mean'])} [{fmt(t.ci_low)}, {fmt(t.ci_high)}]\n{p_label} = {fmt_p(t[p_col])}"
        if notes and t.contrast in notes:
            txt += f"\n{notes[t.contrast]}"
        ax.text(stats_x, i, txt, transform=trans, va="center", ha="left", fontsize=stats_fs)
    ax.text(stats_x, 1.0, "Mean [95% CI]", transform=ax.transAxes, va="bottom", ha="left", fontsize=stats_fs,
            fontweight="bold")
    ax.set_yticks(range(len(ctab)))
    ax.set_yticklabels(labels if show_labels else [])
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_ylim(len(ctab) - 0.45, -0.55)
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks if xticks is not None else np.arange(np.ceil(xlim[0]), np.floor(xlim[1]) + 1e-9, 1.0))
    ax.set_xlabel(xlabel)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def seed_summary(values, seeds=SEEDS, keys=("condition", "iteration")):
    """Mean / SD (ddof=1) over `seeds` per key; requires every seed to be present."""
    import pandas as pd
    rows = []
    for k, part in values[values.seed.isin(seeds)].groupby(list(keys)):
        v = part.dropna(subset=["value"])
        rows.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)),
                         n_seeds=len(v), seeds=",".join(sorted(v.seed)),
                         mean=v.value.mean() if len(v) else float("nan"),
                         sd=v.value.std(ddof=1) if len(v) > 1 else float("nan")))
    return pd.DataFrame(rows)


def curve_grid(values, ylabel, xticks, xlim, baseline=None, ref=None, ref_label=None, ylim=None,
               yticks=None, seeds=ALL_SEEDS, markers=True, base_label="Baseline (no fine-tuning)",
               row_h=1.95, notes=None):
    """3 x 2 condition grid with the layout of manuscript Figure 5.

    values: DataFrame(seed, condition, iteration, value). Seed s1 (if in `seeds`) is overlaid with open
    markers and a dashed line; the mean line and the +/-1 SD band always use s2-s5 only.
    baseline / ref: dict condition -> value (horizontal lines), or None.
    """
    summ = seed_summary(values, SEEDS)
    W, top_pad, row_gap, bot_pad = 7.4, 0.55, 0.72, 1.45
    H = top_pad + 3 * row_h + 2 * row_gap + bot_pad
    left, right, col_gap = 0.11, 0.98, 0.055
    col_w = (right - left - col_gap) / 2.0
    fig = plt.figure(figsize=(W, H))
    if ylim is None:
        allv = list(values[values.seed.isin(seeds)].value.dropna())
        for d in (baseline, ref):
            if d:
                allv += list(d.values())
        lo, hi = min(allv), max(allv)
        pad = 0.06 * (hi - lo)
        ylim = (lo - pad, hi + pad)
    for r_idx, (group_title, conds) in enumerate(ROW_GROUPS):
        top_in = top_pad + r_idx * (row_h + row_gap)
        y0, y1 = 1.0 - (top_in + row_h) / H, 1.0 - top_in / H
        fig.text(left + (right - left) / 2.0, y1 + 0.30 / H, group_title,
                 ha="center", va="bottom", fontsize=12.5, fontweight="bold")
        for c_idx, cond in enumerate(conds):
            ax = fig.add_axes([left + c_idx * (col_w + col_gap), y0, col_w, y1 - y0])
            if baseline is not None and cond in baseline:
                ax.axhline(baseline[cond], zorder=1, **BASELINE_STYLE)
            if ref is not None and cond in ref:
                ax.axhline(ref[cond], color="#999999", lw=1.2, ls="--", zorder=1)
            s = summ[summ.condition == cond].sort_values("iteration")
            xs, ms, sds = s.iteration.to_numpy(float), s["mean"].to_numpy(float), s["sd"].to_numpy(float)
            ax.fill_between(xs, ms - sds, ms + sds, color=MEAN_COLOR, alpha=0.14, linewidth=0, zorder=2)
            for sd in seeds:
                p = values[(values.condition == cond) & (values.seed == sd)].sort_values("iteration")
                if sd == "s1":
                    ax.plot(p.iteration, p.value, color="#000000", ls="--", lw=1.1 if markers else 0.9,
                            marker="o" if markers else None, markersize=5.2, markerfacecolor="white",
                            markeredgecolor="#000000", markeredgewidth=1.0, zorder=4)
                else:
                    ax.plot(p.iteration, p.value, color=SEED_COLOR[sd], ls="-", lw=1.4 if markers else 0.9,
                            marker="o" if markers else None, markersize=5.0, markeredgecolor="white",
                            markeredgewidth=0.6, alpha=0.9, zorder=3)
            ax.plot(xs, ms, color=MEAN_COLOR, lw=2.3 if markers else 1.8, zorder=5)
            ax.set_title(LABEL[cond], pad=6, fontsize=11.5)
            if notes is not None and cond in notes:
                ax.text(0.97, 0.55, notes[cond], transform=ax.transAxes, ha="right", va="center", fontsize=9,
                        color="#444444")
            ax.set_xlim(*xlim)
            ax.set_xticks(xticks)
            ax.set_xticklabels([str(i) for i in xticks] if r_idx == 2 else [])
            ax.set_ylim(*ylim)
            if yticks is not None:
                ax.set_yticks(yticks)
            ax.grid(axis="y", color="#E6E6E6", lw=0.7, zorder=0)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if c_idx == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(axis="y", labelleft=False)
            if r_idx == 2:
                ax.set_xlabel("Training iterations")
    seed_h = seed_handles(seeds, line=True)
    s1 = "s1" in seeds
    extra = [plt.Line2D([0], [0], color=MEAN_COLOR, lw=2.3, label="Mean (s2–s5)" if s1 else "Mean"),
             plt.Rectangle((0, 0), 1, 1, facecolor=MEAN_COLOR, alpha=0.18, edgecolor="none",
                           label="±1 SD (s2–s5)" if s1 else "±1 SD")]
    if baseline is not None:
        extra.append(plt.Line2D([0], [0], label=base_label, **BASELINE_STYLE))
    if ref is not None:
        extra.append(plt.Line2D([0], [0], color="#999999", lw=1.2, ls="--", label=ref_label))
    rows_leg = [(seed_h, 1.8), (extra, 2.0)]
    for k, (handles, hl) in enumerate(rows_leg[::-1]):
        fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 5), frameon=False,
                   bbox_to_anchor=(0.54, (0.10 + k * 0.32) / H), columnspacing=1.0, handlelength=hl,
                   handletextpad=0.45, fontsize=10 if len(handles) > 4 else 11)
    return fig, summ
