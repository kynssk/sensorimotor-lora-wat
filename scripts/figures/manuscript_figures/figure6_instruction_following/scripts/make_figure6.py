"""Manuscript Figure 6: Instruction-following performance and WAT valid response rates.

Iteration 1500, all 6 training conditions in the same order, grouping, colors,
and typography as Manuscript Figures 1-4.

Main figure (and supplementary _with_s1):
  Panel A: Instruction-following accuracy (Relaxed and Strict criteria; n = 80 items)
  Panel B: Valid response rates in the word allocation task (Relaxed and Strict
           criteria; n = 120 trials)

Supplementary figure (and _with_s1):
  WAT valid response rates across all three criteria (Relaxed, Normal, Strict).

All y-axes are unified to 0-100%. Extremely low-validity seeds (e.g., s4 SM
reduced strict 2/120 = 1.7%) are retained without exclusion. Baseline is drawn
as a metric-specific horizontal reference line (not as 4 seed observations).
No new statistical tests are performed.

Reads saved tables only (IF summary.csv/items.csv, wat_validity.csv, WAT
trials.csv, manuscript_audit/results_audit.csv). No training or inference.
Writes only under manuscript_figures/figure6_instruction_following/.
"""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_figure6")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
ARCHIVE = ROOT.parents[1]
P2B = ROOT / "phase2b"
AUDIT = ARCHIVE / "manuscript_audit"
WAT_VAL_SRC = P2B / "analysis" / "experimental" / "wat_validity.csv"
IF_SUM = {s: P2B / "analysis" / s / "if" / "summary.csv" for s in ("s2", "s3", "s4", "s5")}
IF_SUM["s1"] = ROOT / "phase2a" / "analysis" / "s1" / "if" / "summary.csv"
IF_ITEMS = {s: P2B / "analysis" / s / "if" / "items.csv" for s in ("s2", "s3", "s4", "s5")}
IF_ITEMS["s1"] = ROOT / "phase2a" / "analysis" / "s1" / "if" / "items.csv"
WAT_TRIALS = {s: P2B / "analysis" / s / "wat" / "trials.csv" for s in ("s2", "s3", "s4", "s5")}
WAT_TRIALS["s1"] = ROOT / "phase2a" / "analysis" / "s1" / "wat" / "trials.csv"

FIG_DIR = HERE / "figures"
TAB_DIR = HERE / "tables"

SEEDS = ["s2", "s3", "s4", "s5"]
ALL_SEEDS = ["s1"] + SEEDS
ITERATION = 1500

SEED_COLOR = {"s2": "#0072B2", "s3": "#D55E00", "s4": "#009E73", "s5": "#CC79A7"}
MEAN_COLOR = "#222222"
BASELINE_STYLE = {"color": "#333333", "ls": (0, (1.2, 1.6)), "lw": 2.0}

GROUPS = [
    ("Sensorimotor\n(4 dimensions)", ["sm_reduced", "shuffled_reduced"]),
    ("Sensorimotor\n(11 dimensions)", ["sm_full", "shuffled_full"]),
    ("Control A\n(4 dimensions)", ["control_a"]),
    ("Control B\n(4 dimensions)", ["control_b"]),
]
CONDITIONS = [c for _, conds in GROUPS for c in conds]
LABEL = {
    "sm_reduced": "SM\nreduced",
    "shuffled_reduced": "Shuffled\nreduced",
    "sm_full": "SM\nfull",
    "shuffled_full": "Shuffled\nfull",
    "control_a": "Control A",
    "control_b": "Control B",
}
SEED_OFFSET = {"s2": -0.21, "s3": -0.11, "s4": -0.01, "s5": 0.09}
SEED_OFFSET_S1 = {"s1": -0.31, "s2": -0.21, "s3": -0.11, "s4": -0.01, "s5": 0.09}
SUMMARY_OFFSET = 0.25
WIDTHS = [2.35, 2.35, 1.45, 1.45]
GAPS = [0.35, 0.35, 0.72]
XTICK_SIZE = 11.2
PAIR_TICK_SHIFT = 0.03


def apply_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11.5,
        "axes.labelsize": 12,
        "axes.titlesize": 11.8,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11.5,
        "axes.linewidth": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def one_row(df, **keys):
    part = df
    for k, v in keys.items():
        part = part[part[k] == v]
    if len(part) != 1:
        raise SystemExit(f"expected 1 row for {keys}, got {len(part)}")
    return part.iloc[0]


def load_if_values():
    rows = []
    for seed in ALL_SEEDS:
        df = pd.read_csv(IF_SUM[seed])
        sub = df[(df.type == "all") & (df.iteration == ITERATION)]
        for cond in CONDITIONS:
            r = one_row(sub, model=cond)
            for crit, col in (("relaxed", "relaxed_correct"), ("strict", "strict_correct")):
                rows.append({
                    "task": "instruction_following",
                    "criterion": crit,
                    "seed": seed,
                    "condition": cond,
                    "iteration": ITERATION,
                    "n_total": int(r.n),
                    "rate": float(r[col]),
                    "pct": float(r[col]) * 100.0,
                })
    seed_df = pd.DataFrame(rows)

    # Shared baseline from s1/if/summary.csv (iteration 0, type == 'all')
    b_src = pd.read_csv(IF_SUM["s1"])
    b_row = one_row(b_src, model="baseline", iteration=0, type="all")
    base_rows = []
    for crit, col in (("relaxed", "relaxed_correct"), ("strict", "strict_correct")):
        base_rows.append({
            "task": "instruction_following",
            "criterion": crit,
            "seed": "shared",
            "condition": "baseline",
            "iteration": 0,
            "n_total": int(b_row.n),
            "rate": float(b_row[col]),
            "pct": float(b_row[col]) * 100.0,
        })
    return seed_df, pd.DataFrame(base_rows)


def load_wat_validity():
    df = pd.read_csv(WAT_VAL_SRC)
    rows = []
    for seed in ALL_SEEDS:
        for cond in CONDITIONS:
            for crit in ("relaxed", "normal", "strict"):
                r = one_row(df, seed=seed, model=cond, iteration=ITERATION, criterion=crit)
                rows.append({
                    "task": "wat_validity",
                    "criterion": crit,
                    "seed": seed,
                    "condition": cond,
                    "iteration": ITERATION,
                    "n_total": int(r.n_trials),
                    "n_valid": int(r.n_valid),
                    "rate": float(r.valid_rate),
                    "pct": float(r.valid_rate) * 100.0,
                })
    seed_df = pd.DataFrame(rows)

    base_rows = []
    for crit in ("relaxed", "normal", "strict"):
        b = df[(df.model == "baseline") & (df.iteration == 0) & (df.criterion == crit)]
        if sorted(b.seed) != sorted(ALL_SEEDS):
            raise SystemExit(f"baseline wat_validity {crit}: {sorted(b.seed)}")
        if b.valid_rate.nunique() != 1 or b.n_valid.nunique() != 1:
            raise SystemExit(f"baseline wat_validity {crit} differs across seed rows")
        r = b.iloc[0]
        base_rows.append({
            "task": "wat_validity",
            "criterion": crit,
            "seed": "shared",
            "condition": "baseline",
            "iteration": 0,
            "n_total": int(r.n_trials),
            "n_valid": int(r.n_valid),
            "rate": float(r.valid_rate),
            "pct": float(r.valid_rate) * 100.0,
        })
    return seed_df, pd.DataFrame(base_rows)


def summarize(df, seeds):
    rows = []
    for (task, crit), g in df[df.seed.isin(seeds)].groupby(["task", "criterion"], sort=False):
        for cond in CONDITIONS:
            part = g[g.condition == cond]
            if sorted(part.seed) != sorted(seeds):
                raise SystemExit(f"{task} {crit} {cond}: {sorted(part.seed)}")
            v = part["rate"].to_numpy(float)
            rows.append({
                "task": task, "criterion": crit, "condition": cond, "n_seeds": len(part),
                "rate_mean": float(v.mean()), "rate_sd": float(v.std(ddof=1)),
                "rate_min": float(v.min()), "rate_max": float(v.max()),
                "pct_mean": float(v.mean() * 100.0), "pct_sd": float(v.std(ddof=1) * 100.0),
                "pct_min": float(v.min() * 100.0), "pct_max": float(v.max() * 100.0),
            })
    return pd.DataFrame(rows)


def recompute_checks(if_seed, if_base, wat_seed, wat_base):
    rows = []

    # 1. Recompute IF accuracy from items.csv
    for seed in ALL_SEEDS:
        items = pd.read_csv(IF_ITEMS[seed])
        for cond in CONDITIONS:
            sub = items[(items.model == cond) & (items.iteration == ITERATION)]
            for crit, col in (("relaxed", "relaxed_correct"), ("strict", "strict_correct")):
                t = one_row(if_seed, seed=seed, condition=cond, criterion=crit)
                rv = float(sub[col].astype(float).mean())
                rows.append({
                    "task": "instruction_following", "seed": seed, "condition": cond,
                    "criterion": crit, "table_value": float(t.rate), "recomputed_value": rv,
                    "abs_diff": abs(float(t.rate) - rv), "match": abs(float(t.rate) - rv) <= 1e-12,
                })
        if seed == "s1":
            sub = items[(items.model == "baseline") & (items.iteration == 0)]
            for crit, col in (("relaxed", "relaxed_correct"), ("strict", "strict_correct")):
                t = one_row(if_base, criterion=crit)
                rv = float(sub[col].astype(float).mean())
                rows.append({
                    "task": "instruction_following", "seed": "shared (s1 items.csv)",
                    "condition": "baseline", "criterion": crit,
                    "table_value": float(t.rate), "recomputed_value": rv,
                    "abs_diff": abs(float(t.rate) - rv), "match": abs(float(t.rate) - rv) <= 1e-12,
                })

    # 2. Recompute WAT valid rate from trials.csv
    for seed in ALL_SEEDS:
        trials = pd.read_csv(WAT_TRIALS[seed])
        for cond in CONDITIONS:
            sub = trials[(trials.model == cond) & (trials.iteration == ITERATION)]
            for crit in ("relaxed", "normal", "strict"):
                t = one_row(wat_seed, seed=seed, condition=cond, criterion=crit)
                rv = float(sub[f"valid_{crit}"].astype(bool).mean())
                rows.append({
                    "task": "wat_validity", "seed": seed, "condition": cond,
                    "criterion": crit, "table_value": float(t.rate), "recomputed_value": rv,
                    "abs_diff": abs(float(t.rate) - rv), "match": abs(float(t.rate) - rv) <= 1e-12,
                })
        sub_b = trials[(trials.model == "baseline") & (trials.iteration == 0)]
        for crit in ("relaxed", "normal", "strict"):
            t = one_row(wat_base, criterion=crit)
            rv = float(sub_b[f"valid_{crit}"].astype(bool).mean())
            rows.append({
                "task": "wat_validity", "seed": f"shared ({seed} trials.csv)",
                "condition": "baseline", "criterion": crit,
                "table_value": float(t.rate), "recomputed_value": rv,
                "abs_diff": abs(float(t.rate) - rv), "match": abs(float(t.rate) - rv) <= 1e-12,
            })
    return pd.DataFrame(rows)


def audit_checks(if_summ, if_base, wat_seed):
    ra = pd.read_csv(AUDIT / "results_audit.csv", dtype=str).set_index("id")
    rows = []

    def add(src, item, ours, ref, tol, note=""):
        rows.append({
            "audit_source": src, "item": item, "figure_value": ours,
            "reference_value": ref, "abs_diff": abs(ours - ref),
            "tolerance": tol, "match": abs(ours - ref) <= tol, "note": note,
        })

    # R44, R45: IF baseline relaxed/strict
    add("results_audit.csv R44", "IF Baseline relaxed accuracy",
        float(one_row(if_base, criterion="relaxed").rate),
        float(ra.loc["R44", "exact_value"]), 1e-9)
    add("results_audit.csv R45", "IF Baseline strict accuracy",
        float(one_row(if_base, criterion="strict").rate),
        float(ra.loc["R45", "exact_value"]), 1e-9)

    # R46-*: 6 conditions IF relaxed/strict (s2-s5 mean)
    for cond in CONDITIONS:
        rid = f"R46-{cond}"
        parts = dict(kv.split("=") for kv in ra.loc[rid, "exact_value"].replace(" ", "").split(";"))
        for crit in ("relaxed", "strict"):
            ours = float(one_row(if_summ, task="instruction_following", criterion=crit, condition=cond).rate_mean)
            add(f"results_audit.csv {rid}", f"IF {cond} {crit} accuracy (s2-s5 mean)",
                ours, float(parts[crit]), 1e-9)

    # R49: WAT relaxed min valid trials across all seeds (s1-s5) and 6 conditions >= 112/120
    rel = wat_seed[wat_seed.criterion == "relaxed"]
    add("results_audit.csv R49", "WAT relaxed min valid_rate (all seeds s1-s5, 6 conds)",
        float(rel.rate.min()), 112.0 / 120.0, 1e-9,
        note=f"min n_valid={int(rel.n_valid.min())}/120")

    # R50: s4 SM reduced strict = 2/120 (0.0166667)
    s4_sm = one_row(wat_seed, seed="s4", condition="sm_reduced", criterion="strict")
    add("results_audit.csv R50", "WAT s4 sm_reduced strict valid_rate",
        float(s4_sm.rate), 2.0 / 120.0, 1e-9,
        note=f"n_valid={int(s4_sm.n_valid)}/120")

    return pd.DataFrame(rows)


def group_axes(fig, left, right, bottom, top):
    unit = (right - left) / (sum(WIDTHS) + sum(GAPS))
    axs, x = [], left
    for j, w in enumerate(WIDTHS):
        ax = fig.add_axes([x, bottom, w * unit, top - bottom],
                          sharey=axs[0] if axs else None)
        axs.append(ax)
        x += w * unit + (GAPS[j] * unit if j < len(GAPS) else 0)
    return axs


def draw_row(axes, seed_df, summ_df, base_pct, seeds, show_titles, show_xticklabels, ylabel):
    offsets = SEED_OFFSET_S1 if "s1" in seeds else SEED_OFFSET
    for ax, (title, conds) in zip(axes, GROUPS):
        ax.axhline(base_pct, zorder=1, **BASELINE_STYLE)
        ax.grid(axis="y", color="#EAEAEA", lw=0.7, zorder=0)
        for i, cond in enumerate(conds):
            part = seed_df[(seed_df.condition == cond) & seed_df.seed.isin(seeds)]
            for _, r in part.iterrows():
                if r.seed == "s1":
                    ax.scatter(i + offsets["s1"], r.pct, s=50, facecolors="none",
                               edgecolors="#000000", linewidths=1.2, zorder=3)
                else:
                    ax.scatter(i + offsets[r.seed], r.pct, s=50, color=SEED_COLOR[r.seed],
                               edgecolors="white", linewidths=0.6, zorder=3)
            srow = summ_df[summ_df.condition == cond].iloc[0]
            m, sd = float(srow.pct_mean), float(srow.pct_sd)
            x = i + SUMMARY_OFFSET
            ax.errorbar(x, m, yerr=sd, fmt="none", ecolor=MEAN_COLOR, elinewidth=1.5,
                        capsize=4.0, capthick=1.5, zorder=4)
            ax.plot([x - 0.09, x + 0.09], [m, m], color=MEAN_COLOR, lw=2.4, zorder=5,
                    solid_capstyle="butt")
        ax.set_xlim(-0.62 if "s1" in seeds else -0.55, len(conds) - 0.45)
        if len(conds) == 2:
            ax.set_xticks([-PAIR_TICK_SHIFT, 1 + PAIR_TICK_SHIFT])
        else:
            ax.set_xticks(range(len(conds)))
        if show_xticklabels:
            ax.set_xticklabels([LABEL[c] for c in conds], fontsize=XTICK_SIZE)
        else:
            ax.set_xticklabels([])
        ax.tick_params(axis="x", length=0, pad=5)
        ax.set_ylim(-5, 106)
        ax.set_yticks([0, 25, 50, 75, 100])
        if show_titles:
            ax.set_title(title, pad=6, fontsize=11.3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    axes[0].set_ylabel(ylabel, fontsize=11.2)
    axes[0].set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.spines["left"].set_visible(False)


def add_bottom_legend(fig, s1, H):
    seed_h = []
    if s1:
        seed_h.append(plt.Line2D([0], [0], marker="o", lw=0, markerfacecolor="none",
                                 markeredgecolor="#000000", markeredgewidth=1.2,
                                 markersize=8.5, label="Seed s1 (exploratory)"))
    for sd in SEEDS:
        seed_h.append(plt.Line2D([0], [0], marker="o", lw=0, color=SEED_COLOR[sd],
                                 markeredgecolor="white", markersize=8.5, label=f"Seed {sd}"))
    sd_h = plt.Line2D([0], [0], color=MEAN_COLOR, lw=1.5, marker="_", markersize=13,
                      markeredgewidth=2.4, label="Mean ± SD (s2–s5)" if s1 else "Mean ± SD")
    base_h = plt.Line2D([0], [0], label="Baseline (no fine-tuning)", **BASELINE_STYLE)

    if s1:
        rows_leg = [(seed_h, 1.0), ([sd_h, base_h], 2.2)]
    else:
        rows_leg = [(seed_h + [sd_h], 1.4), ([base_h], 2.2)]
    for k, (handles, hl) in enumerate(rows_leg[::-1]):
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
                   bbox_to_anchor=(0.55, (0.08 + k * 0.32) / H),
                   columnspacing=1.0, handlelength=hl, handletextpad=0.4)


def make_main_figure(if_seed, if_summ, if_base, wat_seed, wat_summ, wat_base, seeds):
    apply_style()
    s1 = "s1" in seeds
    W = 7.4
    row_h = 1.50
    top_a = 0.88
    intra_gap = 0.28
    panel_gap = 1.25
    bot_pad = 1.25
    H = top_a + 4 * row_h + 2 * intra_gap + panel_gap + bot_pad
    left, right = 0.145, 0.985

    fig = plt.figure(figsize=(W, H))

    # Y positions (top_in from top of figure)
    y_a1 = top_a
    y_a2 = y_a1 + row_h + intra_gap
    y_b1 = y_a2 + row_h + panel_gap
    y_b2 = y_b1 + row_h + intra_gap

    specs = [
        (y_a1, if_seed, if_summ, if_base, "relaxed", True, False, "Relaxed\naccuracy (%)"),
        (y_a2, if_seed, if_summ, if_base, "strict", False, True, "Strict\naccuracy (%)"),
        (y_b1, wat_seed, wat_summ, wat_base, "relaxed", True, False, "Relaxed\nvalid rate (%)"),
        (y_b2, wat_seed, wat_summ, wat_base, "strict", False, True, "Strict\nvalid rate (%)"),
    ]

    first_row_axes = {}
    for idx, (top_in, sdf, sumdf, bdf, crit, show_t, show_x, ylab) in enumerate(specs):
        axs = group_axes(fig, left, right, 1.0 - (top_in + row_h) / H, 1.0 - top_in / H)
        draw_row(
            axs,
            sdf[sdf.criterion == crit],
            sumdf[sumdf.criterion == crit],
            float(one_row(bdf, criterion=crit).pct),
            seeds, show_t, show_x, ylab,
        )
        if idx == 0:
            first_row_axes["A"] = axs[0]
        elif idx == 2:
            first_row_axes["B"] = axs[0]

    for letter, title_txt in (
        ("A", "Instruction-following accuracy (iteration 1500)"),
        ("B", "Valid response rates in the word allocation task (iteration 1500)"),
    ):
        y_top = first_row_axes[letter].get_position().y1 + 0.52 / H
        fig.text(0.01, y_top, letter, fontsize=16, fontweight="bold", va="bottom")
        fig.text(0.055, y_top + 0.01 / H, title_txt, fontsize=12.8, va="bottom")

    add_bottom_legend(fig, s1, H)
    return fig


def make_wat_three_criteria_figure(wat_seed, wat_summ, wat_base, seeds):
    apply_style()
    s1 = "s1" in seeds
    W = 7.4
    row_h = 1.60
    top_pad = 0.88
    intra_gap = 0.30
    bot_pad = 1.25
    H = top_pad + 3 * row_h + 2 * intra_gap + bot_pad
    left, right = 0.145, 0.985

    fig = plt.figure(figsize=(W, H))
    crits = [
        ("relaxed", "Relaxed\nvalid rate (%)", True, False),
        ("normal", "Normal\nvalid rate (%)", False, False),
        ("strict", "Strict\nvalid rate (%)", False, True),
    ]
    top_ax = None
    for k, (crit, ylab, show_t, show_x) in enumerate(crits):
        top_in = top_pad + k * (row_h + intra_gap)
        axs = group_axes(fig, left, right, 1.0 - (top_in + row_h) / H, 1.0 - top_in / H)
        draw_row(
            axs,
            wat_seed[wat_seed.criterion == crit],
            wat_summ[wat_summ.criterion == crit],
            float(one_row(wat_base, criterion=crit).pct),
            seeds, show_t, show_x, ylab,
        )
        if k == 0:
            top_ax = axs[0]

    y_top = top_ax.get_position().y1 + 0.52 / H
    fig.text(0.01, y_top,
             "Valid response rates in the word allocation task across all three criteria (iteration 1500)",
             fontsize=12.5, fontweight="bold", va="bottom")
    add_bottom_legend(fig, s1, H)
    return fig


def save_figure(fig, stem):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=600 if ext == "png" else 300,
                    bbox_inches="tight", pad_inches=0.06, facecolor="white", edgecolor="none")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    if_seed, if_base = load_if_values()
    wat_seed, wat_base = load_wat_validity()
    all_seed = pd.concat([if_seed, wat_seed], ignore_index=True)
    all_base = pd.concat([if_base, wat_base], ignore_index=True)

    summ_s2s5 = summarize(all_seed, SEEDS)
    summ_s1s5 = summarize(all_seed, ALL_SEEDS)

    if_summ = summ_s2s5[summ_s2s5.task == "instruction_following"]
    wat_summ = summ_s2s5[summ_s2s5.task == "wat_validity"]

    rec = recompute_checks(if_seed, if_base, wat_seed, wat_base)
    aud = audit_checks(if_summ, if_base, wat_seed)

    all_seed.to_csv(TAB_DIR / "figure6_seed_values.csv", index=False, float_format="%.10f")
    all_base.to_csv(TAB_DIR / "figure6_baseline.csv", index=False, float_format="%.10f")
    summ_s2s5.to_csv(TAB_DIR / "figure6_condition_summary.csv", index=False, float_format="%.10f")
    summ_s1s5.to_csv(TAB_DIR / "figure6_condition_summary_s1_s5_not_plotted.csv",
                     index=False, float_format="%.10f")
    rec.to_csv(TAB_DIR / "figure6_recompute_check.csv", index=False, float_format="%.12f")
    aud.to_csv(TAB_DIR / "figure6_manuscript_audit_check.csv", index=False, float_format="%.10f")

    save_figure(make_main_figure(if_seed, if_summ, if_base, wat_seed, wat_summ, wat_base, SEEDS),
                FIG_DIR / "figure6_instruction_following")
    save_figure(make_main_figure(if_seed, if_summ, if_base, wat_seed, wat_summ, wat_base, ALL_SEEDS),
                FIG_DIR / "figure6_instruction_following_with_s1")
    save_figure(make_wat_three_criteria_figure(wat_seed, wat_summ, wat_base, SEEDS),
                FIG_DIR / "figure6_supplement_wat_validity_three_criteria")
    save_figure(make_wat_three_criteria_figure(wat_seed, wat_summ, wat_base, ALL_SEEDS),
                FIG_DIR / "figure6_supplement_wat_validity_three_criteria_with_s1")

    print(f"recompute checks: {int(rec.match.sum())}/{len(rec)} match")
    print(f"manuscript_audit checks: {int(aud.match.sum())}/{len(aud)} match")
    if not (rec.match.all() and aud.match.all()):
        raise SystemExit("mismatch found; see tables/")


if __name__ == "__main__":
    main()
