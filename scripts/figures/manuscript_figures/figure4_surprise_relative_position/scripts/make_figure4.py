"""Manuscript Figure 4: relative position of Surprise between Joy and Sadness.

R_y = (y_Surprise - y_Sadness) / (y_Joy - y_Sadness), so R_y = 0 is the height of
Sadness and R_y = 1 the height of Joy. Iteration 1500, relaxed criterion,
denominator threshold 0.01 (same definition as phase2a2/scripts/analyze_wat_detail.py).

Panel A: R_y from each seed's mean coordinates (R_y_from_mean_coords).
Panel B: median of trial-level R_y within each seed (R_y_trial_median).
Main figure: seeds s2-s5 with mean ± SD. Supplementary figure adds exploratory s1;
mean and SD stay s2-s5. Baseline is one shared model, drawn as a reference line.

Reads saved tables only (wat_relative.csv for plotting; WAT trials.csv and
wat_pairwise.csv for checks). No training or inference.
Writes only under manuscript_figures/figure4_surprise_relative_position/.
"""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_figure4")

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
SRC = P2B / "analysis" / "experimental" / "wat_relative.csv"
PAIRWISE = P2B / "analysis" / "experimental" / "wat_pairwise.csv"
TRIALS = {s: P2B / "analysis" / s / "wat" / "trials.csv" for s in ("s2", "s3", "s4", "s5")}
TRIALS["s1"] = ROOT / "phase2a" / "analysis" / "s1" / "wat" / "trials.csv"
FIG_DIR = HERE / "figures"
TAB_DIR = HERE / "tables"

SEEDS = ["s2", "s3", "s4", "s5"]
ALL_SEEDS = ["s1"] + SEEDS
ITERATION = 1500
CRITERION = "relaxed"
THRESHOLD = 0.01
METRICS = [
    ("A", "R_y_from_mean_coords", "Relative position of surprise based on mean coordinates"),
    ("B", "R_y_trial_median", "Median trial-level relative position of surprise"),
]

SEED_COLOR = {"s2": "#0072B2", "s3": "#D55E00", "s4": "#009E73", "s5": "#CC79A7"}
MEAN_COLOR = "#222222"
BASELINE_STYLE = {"color": "#333333", "ls": (0, (1.2, 1.6)), "lw": 2.0}
MIDPOINT_STYLE = {"color": "#666666", "ls": (0, (6, 2.2, 1.2, 2.2)), "lw": 1.4}
ANCHOR_STYLE = {"color": "#BBBBBB", "ls": "-", "lw": 0.9}

GROUPS = [
    ("Sensorimotor\n(4 dimensions)", ["sm_reduced", "shuffled_reduced"]),
    ("Sensorimotor\n(11 dimensions)", ["sm_full", "shuffled_full"]),
    ("Control A\n(4 dimensions)", ["control_a"]),
    ("Control B\n(4 dimensions)", ["control_b"]),
]
CONDITIONS = [c for _, conds in GROUPS for c in conds]
LABEL = {
    "sm_reduced": "SM\nreduced", "shuffled_reduced": "Shuffled\nreduced",
    "sm_full": "SM\nfull", "shuffled_full": "Shuffled\nfull",
    "control_a": "Control A", "control_b": "Control B",
}
SEED_OFFSET = {"s2": -0.21, "s3": -0.11, "s4": -0.01, "s5": 0.09}
SEED_OFFSET_S1 = {"s1": -0.31, "s2": -0.21, "s3": -0.11, "s4": -0.01, "s5": 0.09}
SUMMARY_OFFSET = 0.25
# Same group widths as manuscript Figure 3; the wider left margin for the
# "Sadness 0" / "Joy 1" tick labels needs a wider last gap for the two-line headers.
WIDTHS = [2.35, 2.35, 1.45, 1.45]
GAPS = [0.35, 0.35, 0.8]
XTICK_SIZE = 11.5
PAIR_TICK_SHIFT = 0.03

# Two-decimal values in Phase 2B report section 5.2 (also used in the manuscript).
REPORT_2DP = {
    "R_y_from_mean_coords": {"baseline": 0.98, "sm_reduced": 0.87, "shuffled_reduced": 0.85,
                             "control_a": 0.88, "control_b": 0.97, "sm_full": 0.83,
                             "shuffled_full": 0.78},
    "R_y_trial_median": {"baseline": 0.76, "sm_reduced": 0.82, "shuffled_reduced": 0.74,
                         "control_a": 0.77, "control_b": 1.04, "sm_full": 0.77,
                         "shuffled_full": 0.73},
}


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


def one_row(df, **keys):
    part = df
    for k, v in keys.items():
        part = part[np.isclose(part[k], v)] if isinstance(v, float) else part[part[k] == v]
    if len(part) != 1:
        raise SystemExit(f"expected exactly one row for {keys}, got {len(part)}")
    return part.iloc[0]


def load_values():
    df = pd.read_csv(SRC)
    df = df[(df.criterion == CRITERION) & np.isclose(df.threshold, THRESHOLD)]
    cols = ["n", "n_undefined_Ry", "R_y_from_mean_coords", "R_y_trial_median",
            "R_y_trial_q25", "R_y_trial_q75", "prop_Ry_in_0_1", "prop_Ry_gt_1",
            "prop_Ry_lt_0"]
    rows = []
    for seed in ALL_SEEDS:
        for cond in CONDITIONS:
            r = one_row(df, seed=seed, model=cond, iteration=ITERATION)
            rows.append({"seed": seed, "condition": cond, "iteration": ITERATION,
                         "criterion": CRITERION, "threshold": THRESHOLD,
                         **{c: r[c] for c in cols}})
    seed_df = pd.DataFrame(rows)

    base = df[(df.model == "baseline") & (df.iteration == 0)]
    if sorted(base.seed) != sorted(ALL_SEEDS):
        raise SystemExit(f"baseline rows for seeds {sorted(base.seed)}")
    for c in cols:
        if base[c].nunique() != 1:
            raise SystemExit(f"baseline {c} differs between duplicated seed rows")
    b = base.iloc[0]
    base_df = pd.DataFrame([{"seed": "shared", "condition": "baseline", "iteration": 0,
                             "criterion": CRITERION, "threshold": THRESHOLD,
                             **{c: b[c] for c in cols}}])
    for frame in (seed_df, base_df):
        frame["n"] = frame["n"].astype(int)
        frame["n_undefined_Ry"] = frame["n_undefined_Ry"].astype(int)
    return seed_df, base_df


def summarize(seed_df, seeds):
    rows = []
    for cond in CONDITIONS:
        part = seed_df[(seed_df.condition == cond) & seed_df.seed.isin(seeds)]
        if sorted(part.seed) != sorted(seeds):
            raise SystemExit(f"{cond}: seeds {sorted(part.seed)}")
        row = {"condition": cond, "n_seeds": len(part)}
        for _, metric, _ in METRICS:
            v = part[metric].to_numpy(float)
            row[f"{metric}_mean"] = float(v.mean())
            row[f"{metric}_sd"] = float(v.std(ddof=1))
            row[f"{metric}_min"] = float(v.min())
            row[f"{metric}_max"] = float(v.max())
        rows.append(row)
    return pd.DataFrame(rows)


def recompute(trials, model, iteration):
    v = trials[(trials.model == model) & (trials.iteration == iteration)]
    v = v[v.valid_relaxed.astype(bool)]
    j, s, a = (v[f"{w}_y"].astype(float).to_numpy() for w in ("Joy", "Surprise", "Sadness"))
    denom = j - a
    ok = np.abs(denom) >= THRESHOLD
    ry = np.where(ok, (s - a) / np.where(ok, denom, 1.0), np.nan)
    mj, ms, ma = j.mean(), s.mean(), a.mean()
    mean_ry = (ms - ma) / (mj - ma) if abs(mj - ma) >= THRESHOLD else np.nan
    return {"n": len(v), "n_undefined_Ry": int((~ok).sum()),
            "R_y_from_mean_coords": float(mean_ry), "R_y_trial_median": float(np.nanmedian(ry)),
            "prop_Ry_in_0_1": float(np.mean((ry[ok] >= 0) & (ry[ok] <= 1)))}


def recompute_checks(seed_df, base_df):
    rows = []
    keys = ["n", "n_undefined_Ry", "R_y_from_mean_coords", "R_y_trial_median", "prop_Ry_in_0_1"]

    def add(seed, cond, table_row, rec):
        for k in keys:
            t, r = float(table_row[k]), float(rec[k])
            rows.append({"seed": seed, "condition": cond, "quantity": k, "table_value": t,
                         "recomputed_value": r, "abs_diff": abs(t - r),
                         "match": abs(t - r) <= 1e-12})

    for seed in ALL_SEEDS:
        trials = pd.read_csv(TRIALS[seed])
        for cond in CONDITIONS:
            t = seed_df[(seed_df.seed == seed) & (seed_df.condition == cond)].iloc[0]
            add(seed, cond, t, recompute(trials, cond, ITERATION))
        add(f"shared (from {seed} trials.csv)", "baseline", base_df.iloc[0],
            recompute(trials, "baseline", 0))
    return pd.DataFrame(rows)


def audit_checks(summ, base_df):
    ra = pd.read_csv(AUDIT / "results_audit.csv", dtype=str).set_index("id")
    s = summ.set_index("condition")
    b = base_df.iloc[0]
    rows = []

    def add(src, item, ours, ref, tol, note=""):
        rows.append({"audit_source": src, "item": item, "figure_value": ours,
                     "reference_value": ref, "abs_diff": abs(ours - ref), "tolerance": tol,
                     "match": abs(ours - ref) <= tol, "note": note})

    add("results_audit.csv R33", "Baseline R_y from mean coordinates",
        float(b.R_y_from_mean_coords), float(ra.loc["R33", "exact_value"]), 1e-9)
    for cond in CONDITIONS:
        add(f"results_audit.csv R34-{cond}", f"{cond} mean-coordinate R_y, s2-s5 mean",
            float(s.loc[cond, "R_y_from_mean_coords_mean"]),
            float(ra.loc[f"R34-{cond}", "exact_value"]), 1e-9)
        add(f"results_audit.csv R35-{cond}", f"{cond} trial-median R_y, s2-s5 mean",
            float(s.loc[cond, "R_y_trial_median_mean"]),
            float(ra.loc[f"R35-{cond}", "exact_value"]), 1e-9)

    for metric, ref in REPORT_2DP.items():
        for cond, v2 in ref.items():
            exact = (float(b[metric]) if cond == "baseline"
                     else float(s.loc[cond, f"{metric}_mean"]))
            direct = round(exact, 2)
            if direct == v2:
                add("phase2b_report_ja.md section 5.2", f"{cond} {metric} (2 d.p.)",
                    direct, v2, 0)
                continue
            # Allowed only where manuscript_audit already flags the same discrepancy.
            rid = f"R34-{cond}" if metric == "R_y_from_mean_coords" else f"R35-{cond}"
            flagged = (rid in ra.index and ra.loc[rid, "status"] == "研究者判断が必要"
                       and abs(float(ra.loc[rid, "rounded_value"]) - direct) < 1e-9
                       and abs(float(ra.loc[rid, "manuscript_value"]) - v2) < 1e-9)
            rows.append({"audit_source": "phase2b_report_ja.md section 5.2",
                         "item": f"{cond} {metric} (2 d.p.)", "figure_value": direct,
                         "reference_value": v2, "abs_diff": abs(direct - v2), "tolerance": 0,
                         "match": flagged,
                         "note": (f"KNOWN ROUNDING ISSUE ({rid}, 研究者判断が必要): exact "
                                  f"{exact:.4f} rounds to {direct:.2f}; report and manuscript "
                                  f"show {v2:.2f}") if flagged else "UNEXPECTED MISMATCH"})
    return pd.DataFrame(rows)


def strictly_between(seeds):
    """Proportion of trials with Surprise strictly between Joy and Sadness (R32).

    A separate metric; not plotted in Figure 4.
    """
    pw = pd.read_csv(PAIRWISE)
    pw = pw[pw.criterion == CRITERION]
    rows = []
    base = pw[(pw.model == "baseline") & (pw.iteration == 0)]
    if base.prop_Surprise_strictly_between_y.nunique() != 1:
        raise SystemExit("baseline strictly-between proportion differs between seed rows")
    rows.append({"condition": "baseline", "seeds": "shared",
                 "prop_Surprise_strictly_between_y": float(base.prop_Surprise_strictly_between_y.iloc[0])})
    for cond in CONDITIONS:
        part = pw[(pw.model == cond) & (pw.iteration == ITERATION) & pw.seed.isin(seeds)]
        if sorted(part.seed) != sorted(seeds):
            raise SystemExit(f"pairwise {cond}: seeds {sorted(part.seed)}")
        rows.append({"condition": cond, "seeds": "s2-s5 mean",
                     "prop_Surprise_strictly_between_y": float(part.prop_Surprise_strictly_between_y.mean())})
    out = pd.DataFrame(rows)
    ref = dict(kv.split("=") for kv in
               pd.read_csv(AUDIT / "results_audit.csv", dtype=str).set_index("id")
               .loc["R32", "exact_value"].replace(" ", "").split(";"))
    out["results_audit_R32"] = out.condition.map(lambda c: float(ref[c]))
    out["match_4dp"] = (out.prop_Surprise_strictly_between_y.round(4) == out.results_audit_R32)
    return out


def plot_values_long(seed_df, base_df, summ, seeds, figure_id):
    rows = []
    for panel, metric, _ in METRICS:
        for _, r in seed_df[seed_df.seed.isin(seeds)].iterrows():
            rows.append({"figure": figure_id, "panel": panel, "metric": metric,
                         "condition": r.condition, "element": "seed", "seed": r.seed,
                         "value": r[metric], "n_valid_trials": r.n,
                         "n_undefined_Ry": r.n_undefined_Ry,
                         "source": str(SRC.relative_to(ROOT))})
        for _, r in summ.iterrows():
            for stat in ("mean", "sd"):
                rows.append({"figure": figure_id, "panel": panel, "metric": metric,
                             "condition": r.condition, "element": f"seed_{stat}",
                             "seed": "s2-s5", "value": r[f"{metric}_{stat}"],
                             "n_valid_trials": np.nan, "n_undefined_Ry": np.nan,
                             "source": "computed from s2-s5 seed values (SD: ddof=1)"})
        b = base_df.iloc[0]
        rows.append({"figure": figure_id, "panel": panel, "metric": metric,
                     "condition": "baseline", "element": "baseline_reference",
                     "seed": "shared", "value": b[metric], "n_valid_trials": b.n,
                     "n_undefined_Ry": b.n_undefined_Ry, "source": str(SRC.relative_to(ROOT))})
        for value, element in ((0.0, "anchor_sadness_Ry0"), (0.5, "midpoint_reference_Ry0.5"),
                               (1.0, "anchor_joy_Ry1")):
            rows.append({"figure": figure_id, "panel": panel, "metric": metric,
                         "condition": "all", "element": element, "seed": "",
                         "value": value, "n_valid_trials": np.nan, "n_undefined_Ry": np.nan,
                         "source": "definition of R_y (mathematical reference only)"})
    out = pd.DataFrame(rows)
    for c in ("n_valid_trials", "n_undefined_Ry"):
        out[c] = out[c].astype("Int64")
    return out


def axis_limits(seed_df, base_df, summ):
    vals = [0.0, 1.0]
    for _, metric, _ in METRICS:
        vals.extend(seed_df[metric].to_numpy(float))
        vals.extend(base_df[metric].to_numpy(float))
        vals.extend((summ[f"{metric}_mean"] - summ[f"{metric}_sd"]).to_numpy(float))
        vals.extend((summ[f"{metric}_mean"] + summ[f"{metric}_sd"]).to_numpy(float))
    lo, hi = min(vals), max(vals)
    pad = 0.05 * (hi - lo)
    return float(np.floor((lo - pad) * 10) / 10), float(np.ceil((hi + pad) * 10) / 10)


def group_axes(fig, left, right, bottom, top):
    unit = (right - left) / (sum(WIDTHS) + sum(GAPS))
    axs, x = [], left
    for j, w in enumerate(WIDTHS):
        ax = fig.add_axes([x, bottom, w * unit, top - bottom],
                          sharey=axs[0] if axs else None)
        axs.append(ax)
        x += w * unit + (GAPS[j] * unit if j < len(GAPS) else 0)
    return axs


def draw_row(axes, seed_df, summ, base_value, metric, ylim, seeds):
    offsets = SEED_OFFSET_S1 if "s1" in seeds else SEED_OFFSET
    for ax, (title, conds) in zip(axes, GROUPS):
        for y in (0.0, 1.0):
            ax.axhline(y, zorder=0, **ANCHOR_STYLE)
        ax.axhline(0.5, zorder=1, **MIDPOINT_STYLE)
        ax.axhline(base_value, zorder=1, **BASELINE_STYLE)
        for i, cond in enumerate(conds):
            part = seed_df[(seed_df.condition == cond) & seed_df.seed.isin(seeds)]
            for _, r in part.iterrows():
                if r.seed == "s1":
                    ax.scatter(i + offsets["s1"], r[metric], s=58, facecolors="none",
                               edgecolors="#000000", linewidths=1.2, zorder=3)
                else:
                    ax.scatter(i + offsets[r.seed], r[metric], s=58, color=SEED_COLOR[r.seed],
                               edgecolors="white", linewidths=0.6, zorder=3)
            srow = summ[summ.condition == cond].iloc[0]
            m, sd = srow[f"{metric}_mean"], srow[f"{metric}_sd"]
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
        ax.set_xticklabels([LABEL[c] for c in conds], fontsize=XTICK_SIZE)
        ax.tick_params(axis="x", length=0, pad=6)
        ax.set_ylim(*ylim)
        ax.set_title(title, pad=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    ticks = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
    ticks = [t for t in ticks if ylim[0] <= t <= ylim[1]]
    names = {0.0: "Sadness  0", 1.0: "Joy  1"}
    axes[0].set_yticks(ticks)
    axes[0].set_yticklabels([names.get(t, f"{t:g}") for t in ticks])
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.spines["left"].set_visible(False)


def legend_rows(fig, rows, H):
    step = 0.36 / H
    for k, (handles, hl) in enumerate(rows[::-1]):
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
                   bbox_to_anchor=(0.56, k * step), columnspacing=1.0, handlelength=hl,
                   handletextpad=0.4)


def make_figure(seed_df, summ, base_df, ylim, seeds):
    apply_style()
    s1 = "s1" in seeds
    W = 7.4
    row_h, top_a, between = 2.0, 1.15, 1.6
    H = top_a + 2 * row_h + between + 1.75
    left, right = 0.2, 0.985
    fig = plt.figure(figsize=(W, H))
    rows = []
    for k in range(2):
        top_in = top_a + k * (row_h + between)
        rows.append(group_axes(fig, left, right, 1 - (top_in + row_h) / H, 1 - top_in / H))

    for axs, (letter, metric, text) in zip(rows, METRICS):
        draw_row(axs, seed_df, summ, float(base_df.iloc[0][metric]), metric, ylim, seeds)
        axs[0].set_ylabel("Relative y position\nof Surprise ($R_y$)")
        y_top = axs[0].get_position().y1 + 0.75 / H
        fig.text(0.01, y_top, letter, fontsize=17, fontweight="bold", va="bottom")
        fig.text(0.055, y_top + 0.01 / H, text, fontsize=13.5, va="bottom")

    seed_h = []
    if s1:
        seed_h.append(plt.Line2D([0], [0], marker="o", lw=0, markerfacecolor="none",
                                 markeredgecolor="#000000", markeredgewidth=1.2,
                                 markersize=9, label="Seed s1 (exploratory)"))
    for s in SEEDS:
        seed_h.append(plt.Line2D([0], [0], marker="o", lw=0, color=SEED_COLOR[s],
                                 markeredgecolor="white", markersize=9, label=f"Seed {s}"))
    sd_h = plt.Line2D([0], [0], color=MEAN_COLOR, lw=1.6, marker="_", markersize=14,
                      markeredgewidth=2.6, label="Mean ± SD (s2–s5)" if s1 else "Mean ± SD")
    base_h = plt.Line2D([0], [0], label="Baseline (no fine-tuning)", **BASELINE_STYLE)
    mid_h = plt.Line2D([0], [0], label="Midpoint between Joy and Sadness ($R_y$ = 0.5)",
                       **MIDPOINT_STYLE)
    if s1:
        legend_rows(fig, [(seed_h, 1.0), ([sd_h, base_h], 2.2), ([mid_h], 2.2)], H)
    else:
        legend_rows(fig, [(seed_h + [sd_h], 1.4), ([base_h], 2.2), ([mid_h], 2.2)], H)
    return fig


def save_figure(fig, stem):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=600 if ext == "png" else 300,
                    bbox_inches="tight", pad_inches=0.06, facecolor="white",
                    edgecolor="none")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    seed_df, base_df = load_values()
    summ = summarize(seed_df, SEEDS)
    summ_s1s5 = summarize(seed_df, ALL_SEEDS)

    rec = recompute_checks(seed_df, base_df)
    aud = audit_checks(summ, base_df)
    between = strictly_between(SEEDS)

    seed_df.to_csv(TAB_DIR / "figure4_seed_values.csv", index=False, float_format="%.10f")
    base_df.to_csv(TAB_DIR / "figure4_baseline.csv", index=False, float_format="%.10f")
    summ.to_csv(TAB_DIR / "figure4_condition_summary.csv", index=False, float_format="%.10f")
    summ_s1s5.to_csv(TAB_DIR / "figure4_condition_summary_s1_s5_not_plotted.csv",
                     index=False, float_format="%.10f")
    plot_values_long(seed_df, base_df, summ, SEEDS, "main").to_csv(
        TAB_DIR / "figure4_plot_values.csv", index=False, float_format="%.10f")
    plot_values_long(seed_df, base_df, summ, ALL_SEEDS, "supplement_s1").to_csv(
        TAB_DIR / "figure4_plot_values_with_s1.csv", index=False, float_format="%.10f")
    rec.to_csv(TAB_DIR / "figure4_recompute_check.csv", index=False, float_format="%.12f")
    aud.to_csv(TAB_DIR / "figure4_manuscript_audit_check.csv", index=False, float_format="%.10f")
    between.to_csv(TAB_DIR / "figure4_strictly_between_not_plotted.csv", index=False,
                   float_format="%.10f")

    ylim = axis_limits(seed_df, base_df, summ)
    save_figure(make_figure(seed_df, summ, base_df, ylim, SEEDS),
                FIG_DIR / "figure4_surprise_relative_position")
    save_figure(make_figure(seed_df, summ, base_df, ylim, ALL_SEEDS),
                FIG_DIR / "figure4_surprise_relative_position_with_s1")

    print(f"recompute checks: {int(rec.match.sum())}/{len(rec)} match")
    print(f"manuscript_audit checks: {int(aud.match.sum())}/{len(aud)} match")
    print(f"strictly-between (R32, not plotted): {int(between.match_4dp.sum())}/{len(between)} match")
    print(f"shared ylim: {ylim}")
    print("baseline:", base_df[["R_y_from_mean_coords", "R_y_trial_median"]].iloc[0].to_dict())
    if not (rec.match.all() and aud.match.all() and between.match_4dp.all()):
        raise SystemExit("mismatch found; see tables/")


if __name__ == "__main__":
    main()
