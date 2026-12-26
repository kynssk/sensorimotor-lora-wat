"""Manuscript Figure 3: effects of fine-tuning on spatial-emotion mappings.

Phase 2B confirmatory training seeds s2–s5, iteration 1500, WAT relaxed
criterion, all valid trials. The supplementary version adds exploratory s1 as
open markers; means, SDs, CIs, and tests remain s2–s5.

Reads saved analysis tables only. No training or inference.
Writes only under manuscript_figures/figure3_spatial_emotion_mapping/.
"""

import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_figure3")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
ARCHIVE = ROOT.parents[1]
EXP = ROOT / "phase2b" / "analysis" / "experimental"
AUDIT = ARCHIVE / "manuscript_audit"
FIG_DIR = HERE / "figures"
TAB_DIR = HERE / "tables"

SEEDS = ["s2", "s3", "s4", "s5"]
ALL_SEEDS = ["s1"] + SEEDS
ITERATION = 1500
CRITERION = "relaxed"
DATASET = "all_valid"
EMOTIONS = ["Joy", "Surprise", "Sadness"]

SEED_COLOR = {"s2": "#0072B2", "s3": "#D55E00", "s4": "#009E73", "s5": "#CC79A7"}
MEAN_COLOR = "#222222"
BASELINE_STYLE = {"color": "#333333", "ls": (0, (1.2, 1.6)), "lw": 2.0}
ZERO_STYLE = {"color": "#BBBBBB", "lw": 0.9}
ZERO_C_STYLE = {"color": "#777777", "lw": 1.2, "ls": "-"}

GROUPS = [
    ("sm4", "Sensorimotor\n(4 dimensions)", ["sm_reduced", "shuffled_reduced"]),
    ("sm11", "Sensorimotor\n(11 dimensions)", ["sm_full", "shuffled_full"]),
    ("ctrl_a", "Control A\n(4 dimensions)", ["control_a"]),
    ("ctrl_b", "Control B\n(4 dimensions)", ["control_b"]),
]
CONDITIONS = [c for _, _, conds in GROUPS for c in conds]
LABEL = {
    "sm_reduced": "SM\nreduced", "shuffled_reduced": "Shuffled\nreduced",
    "sm_full": "SM\nfull", "shuffled_full": "Shuffled\nfull",
    "control_a": "Control A", "control_b": "Control B",
}
NAME = {
    "sm_reduced": "SM reduced", "shuffled_reduced": "Shuffled reduced",
    "sm_full": "SM full", "shuffled_full": "Shuffled full",
    "control_a": "Control A", "control_b": "Control B",
}
CONTRASTS = [
    ("sm_reduced", "shuffled_reduced"),
    ("sm_reduced", "control_a"),
    ("sm_reduced", "control_b"),
    ("sm_full", "shuffled_full"),
]
SEED_OFFSET = {"s2": -0.21, "s3": -0.11, "s4": -0.01, "s5": 0.09}
SEED_OFFSET_S1 = {"s1": -0.31, "s2": -0.21, "s3": -0.11, "s4": -0.01, "s5": 0.09}
SUMMARY_OFFSET = 0.25
WIDTHS = [2.35, 2.35, 1.45, 1.45]
# Wider last gap keeps the two-line Control A / Control B headers apart.
GAPS = [0.35, 0.35, 0.55]
XTICK_SIZE = 11.5
PAIR_TICK_SHIFT = 0.03


def apply_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.labelsize": 13,
        "axes.titlesize": 12.5,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "axes.linewidth": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def minus(s):
    return s.replace("-", "\u2212")


def fmt(v, nd=2):
    return minus(f"{v:.{nd}f}")


def fmt_p(p):
    return f"{p:.3f}"[1:] if p < 1 else "1.000"


# ---------------------------------------------------------------- data

def load_tables():
    words = pd.read_csv(EXP / "wat_words.csv")
    prim = pd.read_csv(EXP / "primary_metrics_it1500.csv")
    tests = pd.read_csv(EXP / "tests_confirmatory_s2_s5.csv")
    diffs = pd.read_csv(EXP / "differences_confirmatory_s2_s5.csv")
    pdiffs = pd.read_csv(EXP / "primary_differences.csv")
    return words, prim, tests, diffs, pdiffs


def emotion_values(words):
    y = words[(words.axis == "y") & (words.criterion == CRITERION) & words.word.isin(EMOTIONS)]
    seed_rows = y[(y.iteration == ITERATION) & y.seed.isin(ALL_SEEDS) & y.model.isin(CONDITIONS)]
    seed_rows = seed_rows[["seed", "model", "word", "n", "mean"]].rename(
        columns={"model": "condition", "word": "emotion", "mean": "value", "n": "n_trials"})
    for s in ALL_SEEDS:
        for c in CONDITIONS:
            for e in EMOTIONS:
                k = seed_rows[(seed_rows.seed == s) & (seed_rows.condition == c)
                              & (seed_rows.emotion == e)]
                if len(k) != 1:
                    raise SystemExit(f"wat_words: {s} {c} {e}: {len(k)} rows")
    base = y[(y.model == "baseline") & (y.iteration == 0)]
    base_vals = {}
    for e in EMOTIONS:
        v = base[base.word == e]["mean"].to_numpy(float)
        if len(v) == 0 or np.ptp(v) > 1e-12:
            raise SystemExit(f"Baseline {e} differs across seed copies or is missing")
        n = base[base.word == e]["n"].to_numpy(int)
        base_vals[e] = (float(v[0]), int(n[0]))
    return seed_rows.reset_index(drop=True), base_vals


def primary_values(prim):
    p = prim[(prim.criterion == CRITERION) & (prim.dataset == DATASET)]
    seed_rows = p[p.seed.isin(ALL_SEEDS) & p.model.isin(CONDITIONS)][
        ["seed", "model", "value", "n_trials", "missing"]].rename(columns={"model": "condition"})
    if seed_rows.missing.any():
        raise SystemExit("missing primary metric rows")
    if len(seed_rows) != len(ALL_SEEDS) * len(CONDITIONS):
        raise SystemExit("primary metric rows incomplete")
    b = p[p.model == "baseline"]
    if np.ptp(b.value.to_numpy(float)) > 1e-12:
        raise SystemExit("Baseline primary metric differs across seed copies")
    return seed_rows.reset_index(drop=True), (float(b.value.iloc[0]), int(b.n_trials.iloc[0]))


def summarize(df, keys):
    rows = []
    sub = df[df.seed.isin(SEEDS)]
    for k, part in sub.groupby(keys, sort=False):
        if sorted(part.seed) != SEEDS:
            raise SystemExit(f"{k}: seeds {sorted(part.seed)}")
        v = part.value.to_numpy(float)
        k = k if isinstance(k, tuple) else (k,)
        rows.append({**dict(zip(keys, k)), "n_seeds": len(v), "mean": v.mean(),
                     "sd": v.std(ddof=1), "min": v.min(), "max": v.max(),
                     "n_trials_min": int(part.n_trials.min()),
                     "n_trials_max": int(part.n_trials.max())})
    return pd.DataFrame(rows)


def contrast_table(tests, diffs, pdiffs):
    rows, seed_rows = [], []
    for a, b in CONTRASTS:
        label = f"{a} - {b}"
        t = tests[tests.contrast == label]
        if len(t) != 1:
            raise SystemExit(f"tests: {label}")
        t = t.iloc[0]
        d = diffs[diffs.contrast == label]
        if sorted(d.seed) != SEEDS or d.missing.any():
            raise SystemExit(f"differences: {label}")
        for _, r in d.iterrows():
            seed_rows.append({"contrast": label, "A": a, "B": b, "seed": r.seed,
                              "diff": r["diff"], "n_A": r.n_A, "n_B": r.n_B,
                              "source": "differences_confirmatory_s2_s5.csv"})
        s1 = pdiffs[(pdiffs.seed == "s1") & (pdiffs.contrast == label)]
        if len(s1) == 1:
            r = s1.iloc[0]
            seed_rows.append({"contrast": label, "A": a, "B": b, "seed": "s1",
                              "diff": r["diff"], "n_A": r.get("n_A", np.nan),
                              "n_B": r.get("n_B", np.nan),
                              "source": "primary_differences.csv (s1, supplementary only)"})
        rows.append({"contrast": label, "A": a, "B": b, "n": int(t.n), "mean": t["mean"],
                     "sd": t.sd, "se": t.se, "ci_low": t.ci_low, "ci_high": t.ci_high,
                     "t": t.t, "df": int(t.df), "p_uncorrected": t.p, "holm_p": t.holm_p,
                     "dz": t.dz, "n_positive": int(t.n_positive),
                     "n_negative": int(t.n_negative), "family_size": int(t.family_size),
                     "holm_applied": bool(t.holm_applied)})
    return pd.DataFrame(rows), pd.DataFrame(seed_rows)


# ---------------------------------------------------------------- checks

def recompute_checks(emo, emo_base, prim_seed, prim_base, ctab, cseed):
    rows = []

    def add(item, table_value, recomputed, tol=1e-9):
        rows.append({"item": item, "table_value": table_value, "recomputed_value": recomputed,
                     "abs_diff": abs(table_value - recomputed), "tolerance": tol,
                     "match": abs(table_value - recomputed) <= tol})

    e = emo.pivot_table(index=["seed", "condition"], columns="emotion", values="value")
    n = emo.pivot_table(index=["seed", "condition"], columns="emotion", values="n_trials")
    for _, r in prim_seed.iterrows():
        k = (r.seed, r.condition)
        add(f"{r.seed} {r.condition}: Joy-Sadness y (primary) = Joy y - Sadness y (wat_words)",
            float(r.value), float(e.loc[k, "Joy"] - e.loc[k, "Sadness"]))
        add(f"{r.seed} {r.condition}: n_trials (primary) = n (wat_words, Joy)",
            float(r.n_trials), float(n.loc[k, "Joy"]), 0)
    add("Baseline Joy-Sadness y = Joy y - Sadness y",
        prim_base[0], emo_base["Joy"][0] - emo_base["Sadness"][0])

    pv = prim_seed.set_index(["seed", "condition"]).value
    for _, r in cseed[cseed.seed.isin(SEEDS)].iterrows():
        add(f"{r.seed} {r.contrast}: paired diff = A - B (primary)",
            float(r["diff"]), float(pv[(r.seed, r.A)] - pv[(r.seed, r.B)]))

    ps = []
    for _, t in ctab.iterrows():
        d = cseed[(cseed.contrast == t.contrast) & cseed.seed.isin(SEEDS)]["diff"].to_numpy(float)
        m, sd = d.mean(), d.std(ddof=1)
        se = sd / np.sqrt(len(d))
        tval = m / se
        p = 2 * stats.t.sf(abs(tval), len(d) - 1)
        q = stats.t.ppf(0.975, len(d) - 1)
        ps.append(p)
        for name, ours, theirs in (("mean", m, t["mean"]), ("sd", sd, t.sd), ("t", tval, t.t),
                                   ("p_uncorrected", p, t.p_uncorrected),
                                   ("ci_low", m - q * se, t.ci_low),
                                   ("ci_high", m + q * se, t.ci_high), ("dz", m / sd, t.dz)):
            add(f"{t.contrast}: {name}", float(theirs), float(ours))
    order = np.argsort(ps)
    holm = np.empty(len(ps))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        holm[i] = running
    for (_, t), h in zip(ctab.iterrows(), holm):
        add(f"{t.contrast}: holm_p", float(t.holm_p), float(h))
    return pd.DataFrame(rows)


def audit_checks(emo_sum, emo_base, prim_sum, prim_base, ctab):
    ra = pd.read_csv(AUDIT / "results_audit.csv", dtype=str).set_index("id")
    rows = []

    def num(txt, key):
        return float(re.search(rf"{key}=\[?(-?[\d.]+)", txt).group(1))

    def add(src, item, ours, ref, tol=1e-9):
        rows.append({"audit_source": src, "item": item, "figure_value": ours, "audit_value": ref,
                     "abs_diff": abs(ours - ref), "tolerance": tol, "match": abs(ours - ref) <= tol})

    add("results_audit.csv R21", "Baseline Joy-Sadness y", prim_base[0],
        float(ra.loc["R21", "exact_value"]))
    ps = prim_sum.set_index("condition")
    for c in CONDITIONS:
        txt = ra.loc[f"R22-{c}", "exact_value"]
        add(f"results_audit.csv R22-{c}", f"{c} Joy-Sadness mean s2-s5", ps.loc[c, "mean"],
            num(txt, "mean"))
        add(f"results_audit.csv R22-{c}", f"{c} Joy-Sadness SD s2-s5", ps.loc[c, "sd"],
            num(txt, "sd"))
    for _, t in ctab.iterrows():
        txt = ra.loc[f"R23-{t.contrast}", "exact_value"]
        ci = re.search(r"CI=\[(-?[\d.]+),(-?[\d.]+)\]", txt)
        add(f"results_audit.csv R23", f"{t.contrast}: mean difference", t["mean"], num(txt, "mean"))
        add(f"results_audit.csv R23", f"{t.contrast}: 95% CI low", t.ci_low, float(ci.group(1)))
        add(f"results_audit.csv R23", f"{t.contrast}: 95% CI high", t.ci_high, float(ci.group(2)))
        add(f"results_audit.csv R23", f"{t.contrast}: Holm p", t.holm_p, num(txt, "holm"))
        add(f"results_audit.csv R23", f"{t.contrast}: t", t.t, num(txt, "t"))
        add(f"results_audit.csv R23", f"{t.contrast}: dz", t.dz, num(txt, "dz"))
    for e in EMOTIONS:
        add(f"results_audit.csv R24-base-{e}", f"Baseline {e} mean y", emo_base[e][0],
            float(ra.loc[f"R24-base-{e}", "exact_value"]))
    es = emo_sum.set_index(["condition", "emotion"])
    for c in ("shuffled_full", "sm_reduced"):
        for e in ("Joy", "Sadness"):
            add(f"results_audit.csv R25-{c}-{e}", f"{c} {e} mean y s2-s5", es.loc[(c, e), "mean"],
                float(ra.loc[f"R25-{c}-{e}", "exact_value"]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- drawing

def group_axes(fig, left, right, bottom, top, sharey=None):
    unit = (right - left) / (sum(WIDTHS) + sum(GAPS))
    axs, x = [], left
    for j, w in enumerate(WIDTHS):
        ax = fig.add_axes([x, bottom, w * unit, top - bottom],
                          sharey=sharey if j == 0 else axs[0])
        axs.append(ax)
        x += w * unit + (GAPS[j] * unit if j < len(GAPS) else 0)
    return axs


def draw_group_row(axes, values, summ, baseline, ylim, seeds, show_titles, show_xticks,
                   zero_line=True):
    offsets = SEED_OFFSET_S1 if "s1" in seeds else SEED_OFFSET
    for ax, (_, title, conds) in zip(axes, GROUPS):
        if baseline is not None:
            ax.axhline(baseline, zorder=1, **BASELINE_STYLE)
        if zero_line:
            ax.axhline(0, zorder=0, **ZERO_STYLE)
        for i, cond in enumerate(conds):
            part = values[values.condition == cond]
            for _, r in part.iterrows():
                if r.seed not in seeds:
                    continue
                if r.seed == "s1":
                    ax.scatter(i + offsets["s1"], r.value, s=58, facecolors="none",
                               edgecolors="#000000", linewidths=1.2, zorder=3)
                else:
                    ax.scatter(i + offsets[r.seed], r.value, s=58, color=SEED_COLOR[r.seed],
                               edgecolors="white", linewidths=0.6, zorder=3)
            srow = summ[summ.condition == cond].iloc[0]
            m, sd = srow["mean"], srow["sd"]
            x = i + SUMMARY_OFFSET
            ax.errorbar(x, m, yerr=sd, fmt="none", ecolor=MEAN_COLOR, elinewidth=1.6,
                        capsize=4.5, capthick=1.6, zorder=4)
            ax.plot([x - 0.09, x + 0.09], [m, m], color=MEAN_COLOR, lw=2.6, zorder=5,
                    solid_capstyle="butt")
        ax.set_xlim(-0.62 if "s1" in seeds else -0.55, len(conds) - 0.45)
        if len(conds) == 2:
            ax.set_xticks([-PAIR_TICK_SHIFT, 1 + PAIR_TICK_SHIFT])
        else:
            ax.set_xticks(range(len(conds)))
        if show_xticks:
            ax.set_xticklabels([LABEL[c] for c in conds], fontsize=XTICK_SIZE)
        else:
            ax.set_xticklabels([])
        ax.tick_params(axis="x", length=0, pad=6)
        ax.set_ylim(*ylim)
        if show_titles:
            ax.set_title(title, pad=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.spines["left"].set_visible(False)


def draw_forest(ax, ctab, cseed, xlim, seeds, stats_x=1.03):
    offsets = SEED_OFFSET_S1 if "s1" in seeds else SEED_OFFSET
    ax.axvline(0, zorder=0, **ZERO_C_STYLE)
    labels = []
    for i, (_, t) in enumerate(ctab.iterrows()):
        part = cseed[cseed.contrast == t.contrast]
        for _, r in part.iterrows():
            if r.seed not in seeds:
                continue
            if r.seed == "s1":
                ax.scatter(r["diff"], i + offsets["s1"], s=58, facecolors="none",
                           edgecolors="#000000", linewidths=1.2, zorder=3)
            else:
                ax.scatter(r["diff"], i + offsets[r.seed], s=58, color=SEED_COLOR[r.seed],
                           edgecolors="white", linewidths=0.6, zorder=3)
        y = i + SUMMARY_OFFSET
        ax.plot([t.ci_low, t.ci_high], [y, y], color=MEAN_COLOR, lw=2.4,
                solid_capstyle="butt", zorder=4)
        ax.plot(t["mean"], y, marker="D", ms=8.5, color=MEAN_COLOR, mec="white", mew=0.8,
                lw=0, zorder=5)
        labels.append(f"{NAME[t.A]} \u2212\n{NAME[t.B]}")
        trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
        ax.text(stats_x, i, f"{fmt(t['mean'])} [{fmt(t.ci_low)}, {fmt(t.ci_high)}]\n"
                f"Holm p = {fmt_p(t.holm_p)}", transform=trans, va="center", ha="left",
                fontsize=12)
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transAxes)
    ax.text(stats_x, 1.0, "Mean [95% CI]", transform=trans, va="bottom", ha="left",
            fontsize=12, fontweight="bold")
    ax.set_yticks(range(len(ctab)))
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_ylim(len(ctab) - 0.45, -0.55)
    ax.set_xlim(*xlim)
    ax.set_xticks(np.arange(np.ceil(xlim[0]), np.floor(xlim[1]) + 1e-9, 1.0))
    ax.set_xlabel("Paired difference in Joy \u2212 Sadness y (seed level)")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def seed_handles(seeds):
    h = []
    if "s1" in seeds:
        h.append(plt.Line2D([0], [0], marker="o", lw=0, markerfacecolor="none",
                            markeredgecolor="#000000", markeredgewidth=1.2, markersize=9,
                            label="Seed s1 (exploratory)"))
    for s in SEEDS:
        h.append(plt.Line2D([0], [0], marker="o", lw=0, color=SEED_COLOR[s],
                            markeredgecolor="white", markersize=9, label=f"Seed {s}"))
    return h


def sd_handle(label="Mean ± SD"):
    return plt.Line2D([0], [0], color=MEAN_COLOR, lw=1.6, marker="_", markersize=14,
                      markeredgewidth=2.6, label=label)


def ci_handle(label="Mean difference and 95% CI"):
    return plt.Line2D([0], [0], color=MEAN_COLOR, lw=2.4, marker="D", markersize=8,
                      markeredgecolor="white", label=label)


def base_handle():
    return plt.Line2D([0], [0], label="Baseline (no fine-tuning)", **BASELINE_STYLE)


def panel_label(fig, ax, letter, text, H, gap_in=0.62):
    pos = ax.get_position()
    y = pos.y1 + gap_in / H
    fig.text(0.01, y, letter, fontsize=17, fontweight="bold", va="bottom")
    fig.text(0.055, y + 0.012 / H * 1.0, text, fontsize=13.5, va="bottom")


class Layout:
    """Vertical layout in inches, converted to figure fractions."""

    def __init__(self, H):
        self.H = H

    def frac(self, top_in, height_in):
        top = 1 - top_in / self.H
        return top - height_in / self.H, top


def draw_panel_a(fig, L, top_in, seeds, emo, emo_sum, emo_base, ylim, left, right,
                 row_h=1.35, gap=0.22, bottom_xticks=True):
    rows = []
    t = top_in
    for k, e in enumerate(EMOTIONS):
        b, tp = L.frac(t, row_h)
        axs = group_axes(fig, left, right, b, tp)
        draw_group_row(axs, emo[emo.emotion == e], emo_sum[emo_sum.emotion == e],
                       emo_base[e][0], ylim, seeds, show_titles=(k == 0),
                       show_xticks=bottom_xticks and (k == len(EMOTIONS) - 1))
        axs[0].set_yticks(np.arange(ylim[0], ylim[1] + 1e-9, 3))
        axs[0].set_ylim(*ylim)
        axs[0].set_ylabel(e, fontsize=13.5)
        rows.append(axs)
        t += row_h + gap
    mid_top = rows[0][0].get_position().y1
    mid_bot = rows[-1][0].get_position().y0
    fig.text(0.012, (mid_top + mid_bot) / 2, "Mean y coordinate", rotation=90,
             va="center", ha="left", fontsize=13)
    return rows, t - gap


def draw_panel_b(fig, L, top_in, seeds, prim, prim_sum, prim_base, ylim, left, right,
                 height=1.75, titles=True):
    b, tp = L.frac(top_in, height)
    axs = group_axes(fig, left, right, b, tp)
    draw_group_row(axs, prim, prim_sum, prim_base[0], ylim, seeds, show_titles=titles,
                   show_xticks=True)
    axs[0].set_yticks(np.arange(ylim[0], ylim[1] + 1e-9, 3))
    axs[0].set_ylim(*ylim)
    axs[0].set_ylabel("Joy \u2212 Sadness\ny difference")
    return axs


def draw_panel_c(fig, L, top_in, seeds, ctab, cseed, xlim, left, right, height=2.0):
    b, tp = L.frac(top_in, height)
    ax = fig.add_axes([left, b, right - left, tp - b])
    draw_forest(ax, ctab, cseed, xlim, seeds)
    return ax


def legend_rows(fig, rows, H, bottom_in=0.0):
    y = bottom_in / H
    step = 0.36 / H
    for k, handles in enumerate(rows[::-1]):
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
                   bbox_to_anchor=(0.55, y + k * step), columnspacing=1.0, handlelength=1.6,
                   handletextpad=0.4)


A_ROW_H, A_GAP, B_H, C_H = 1.25, 0.32, 1.6, 1.9


def make_combined(seeds, d):
    apply_style()
    top_a = 1.15
    end_a = top_a + 3 * A_ROW_H + 2 * A_GAP
    top_b = end_a + 1.25
    top_c = top_b + B_H + 1.35
    W, H = 7.4, top_c + C_H + 1.45 + (0.36 if "s1" in seeds else 0)
    fig = plt.figure(figsize=(W, H))
    L = Layout(H)
    left, right = 0.17, 0.985

    rows_a, _ = draw_panel_a(fig, L, top_a, seeds, d["emo"], d["emo_sum"], d["emo_base"],
                             d["ylim_a"], left, right, row_h=A_ROW_H, gap=A_GAP)
    panel_label(fig, rows_a[0][0], "A", "Vertical positions of emotion words", H, gap_in=0.66)

    axs_b = draw_panel_b(fig, L, top_b, seeds, d["prim"], d["prim_sum"], d["prim_base"],
                         d["ylim_b"], left, right, height=B_H, titles=False)
    panel_label(fig, axs_b[0], "B", "Vertical separation between joy and sadness", H,
                gap_in=0.22)

    ax_c = draw_panel_c(fig, L, top_c, seeds, d["ctab"], d["cseed"], d["xlim_c"], 0.30, 0.66,
                        height=C_H)
    panel_label(fig, ax_c, "C", "Planned contrasts in Joy \u2212 Sadness y (s2\u2013s5)", H,
                gap_in=0.42)

    legend_rows(fig, combined_legend(seeds), H)
    return fig


def make_compact(seeds, d):
    """One-page version: Panel A and B share condition columns; labels under B only."""
    apply_style()
    row_h, gap = 0.9, 0.2
    top_a = 0.95
    end_a = top_a + 3 * row_h + 2 * gap
    top_b = end_a + 0.42
    b_h = 1.1
    top_c = top_b + b_h + 1.12
    c_h = 1.8
    W, H = 7.4, top_c + c_h + 1.25 + (0.36 if "s1" in seeds else 0)
    fig = plt.figure(figsize=(W, H))
    L = Layout(H)
    left, right = 0.175, 0.985

    rows_a, _ = draw_panel_a(fig, L, top_a, seeds, d["emo"], d["emo_sum"], d["emo_base"],
                             d["ylim_a"], left, right, row_h=row_h, gap=gap,
                             bottom_xticks=False)
    for axs in rows_a:
        axs[0].set_yticks([-6, 0, 6])
        axs[0].set_ylim(*d["ylim_a"])
    panel_label(fig, rows_a[0][0], "A", "Vertical positions of emotion words", H, gap_in=0.6)

    axs_b = draw_panel_b(fig, L, top_b, seeds, d["prim"], d["prim_sum"], d["prim_base"],
                         d["ylim_b"], left, right, height=b_h, titles=False)
    axs_b[0].set_yticks([0, 4, 8, 12])
    axs_b[0].set_ylim(*d["ylim_b"])
    panel_label(fig, axs_b[0], "B", "Vertical separation between joy and sadness", H,
                gap_in=0.08)

    ax_c = draw_panel_c(fig, L, top_c, seeds, d["ctab"], d["cseed"], d["xlim_c"], 0.30, 0.655,
                        height=c_h)
    panel_label(fig, ax_c, "C", "Planned contrasts in Joy \u2212 Sadness y (s2\u2013s5)", H,
                gap_in=0.36)

    legend_rows(fig, combined_legend(seeds), H)
    return fig


def combined_legend(seeds):
    if "s1" in seeds:
        return [seed_handles(seeds),
                [sd_handle("Mean ± SD (A, B)"), ci_handle("Mean difference, 95% CI (C)")],
                [base_handle()]]
    return [seed_handles(seeds) + [sd_handle("Mean ± SD (A, B)")],
            [base_handle(), ci_handle("Mean difference, 95% CI (C)")]]


def make_panel_a(seeds, d):
    apply_style()
    W, H = 7.4, 1.15 + 3 * A_ROW_H + 2 * A_GAP + 1.55
    fig = plt.figure(figsize=(W, H))
    L = Layout(H)
    rows, _ = draw_panel_a(fig, L, 1.15, seeds, d["emo"], d["emo_sum"], d["emo_base"],
                           d["ylim_a"], 0.17, 0.985, row_h=A_ROW_H, gap=A_GAP)
    panel_label(fig, rows[0][0], "A", "Vertical positions of emotion words", H, gap_in=0.66)
    legend_rows(fig, [seed_handles(seeds) + [sd_handle()], [base_handle()]], H)
    return fig


def make_panel_b(seeds, d):
    apply_style()
    W, H = 7.4, 1.15 + B_H + 1.55
    fig = plt.figure(figsize=(W, H))
    L = Layout(H)
    axs = draw_panel_b(fig, L, 1.15, seeds, d["prim"], d["prim_sum"], d["prim_base"],
                       d["ylim_b"], 0.17, 0.985, height=B_H, titles=True)
    panel_label(fig, axs[0], "B", "Vertical separation between joy and sadness", H,
                gap_in=0.66)
    legend_rows(fig, [seed_handles(seeds) + [sd_handle()], [base_handle()]], H)
    return fig


def make_panel_c(seeds, d):
    apply_style()
    W, H = 7.4, 0.75 + C_H + 1.15
    fig = plt.figure(figsize=(W, H))
    L = Layout(H)
    ax = draw_panel_c(fig, L, 0.75, seeds, d["ctab"], d["cseed"], d["xlim_c"], 0.30, 0.66,
                      height=C_H)
    panel_label(fig, ax, "C", "Planned contrasts in Joy \u2212 Sadness y (s2\u2013s5)", H,
                gap_in=0.42)
    legend_rows(fig, [seed_handles(seeds) + [ci_handle()]], H)
    return fig


def save_figure(fig, stem):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=600 if ext == "png" else 300,
                    bbox_inches="tight", pad_inches=0.06, facecolor="white", edgecolor="none")
    plt.close(fig)


# ---------------------------------------------------------------- main

def axis_limits(d):
    emo = d["emo"]
    s = d["emo_sum"]
    vals = np.concatenate([emo.value, [v for v, _ in d["emo_base"].values()],
                           s["mean"] - s["sd"], s["mean"] + s["sd"], [0.0]])
    ylim_a = (3 * np.floor(vals.min() / 3 - 0.05), 3 * np.ceil(vals.max() / 3 + 0.05))
    p, ps = d["prim"], d["prim_sum"]
    vals = np.concatenate([p.value, [d["prim_base"][0]], ps["mean"] + ps["sd"], [0.0]])
    ylim_b = (0.0, 3 * np.ceil(vals.max() / 3 + 0.05))
    c, ct = d["cseed"], d["ctab"]
    vals = np.concatenate([c["diff"], ct.ci_low, ct.ci_high, [0.0]])
    xlim_c = (np.floor(vals.min() - 0.3), np.ceil(vals.max() + 0.3))
    return ylim_a, ylim_b, xlim_c


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    words, prim_t, tests, diffs, pdiffs = load_tables()
    emo, emo_base = emotion_values(words)
    prim, prim_base = primary_values(prim_t)
    emo_sum = summarize(emo, ["condition", "emotion"])
    prim_sum = summarize(prim, ["condition"])
    ctab, cseed = contrast_table(tests, diffs, pdiffs)

    rec = recompute_checks(emo, emo_base, prim, prim_base, ctab, cseed)
    aud = audit_checks(emo_sum, emo_base, prim_sum, prim_base, ctab)
    rec.to_csv(TAB_DIR / "figure3_recompute_check.csv", index=False, float_format="%.12g")
    aud.to_csv(TAB_DIR / "figure3_manuscript_audit_check.csv", index=False, float_format="%.10f")

    emo.to_csv(TAB_DIR / "figure3_panelA_emotion_y_seed.csv", index=False, float_format="%.10f")
    eb = pd.DataFrame([{"emotion": e, "baseline_mean_y": v, "baseline_n_trials": n,
                        "source": "wat_words.csv (model=baseline, iteration=0, relaxed)"}
                       for e, (v, n) in emo_base.items()])
    emo_sum.merge(eb[["emotion", "baseline_mean_y"]], on="emotion").to_csv(
        TAB_DIR / "figure3_panelA_emotion_y_summary.csv", index=False, float_format="%.10f")
    eb.to_csv(TAB_DIR / "figure3_panelA_baseline.csv", index=False, float_format="%.10f")
    prim.to_csv(TAB_DIR / "figure3_panelB_joy_sadness_seed.csv", index=False, float_format="%.10f")
    prim_sum.assign(baseline_value=prim_base[0], baseline_n_trials=prim_base[1]).to_csv(
        TAB_DIR / "figure3_panelB_joy_sadness_summary.csv", index=False, float_format="%.10f")
    cseed.to_csv(TAB_DIR / "figure3_panelC_paired_differences.csv", index=False,
                 float_format="%.10f")
    ctab.to_csv(TAB_DIR / "figure3_panelC_contrast_tests.csv", index=False, float_format="%.12g")

    d = {"emo": emo, "emo_sum": emo_sum, "emo_base": emo_base, "prim": prim,
         "prim_sum": prim_sum, "prim_base": prim_base, "ctab": ctab, "cseed": cseed}
    d["ylim_a"], d["ylim_b"], d["xlim_c"] = axis_limits(d)

    save_figure(make_combined(SEEDS, d), FIG_DIR / "figure3_spatial_emotion_mapping")
    save_figure(make_panel_a(SEEDS, d), FIG_DIR / "figure3_panelA_emotion_y")
    save_figure(make_panel_b(SEEDS, d), FIG_DIR / "figure3_panelB_joy_sadness")
    save_figure(make_panel_c(SEEDS, d), FIG_DIR / "figure3_panelC_contrasts")
    save_figure(make_combined(ALL_SEEDS, d), FIG_DIR / "figure3_spatial_emotion_mapping_with_s1")
    save_figure(make_compact(SEEDS, d), FIG_DIR / "figure3_spatial_emotion_mapping_compact")
    save_figure(make_compact(ALL_SEEDS, d),
                FIG_DIR / "figure3_spatial_emotion_mapping_compact_with_s1")

    print(f"recompute checks: {int(rec.match.sum())}/{len(rec)} match")
    print(f"manuscript_audit checks: {int(aud.match.sum())}/{len(aud)} match")
    print("limits:", d["ylim_a"], d["ylim_b"], d["xlim_c"])
    if not rec.match.all() or not aud.match.all():
        raise SystemExit("mismatch found; see tables/*_check.csv")


if __name__ == "__main__":
    main()
