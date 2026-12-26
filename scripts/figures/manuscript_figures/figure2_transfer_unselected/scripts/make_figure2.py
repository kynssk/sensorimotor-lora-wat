"""Manuscript Figure 2: transfer to unselected sensorimotor dimensions.

Phase 2B confirmatory training seeds s2–s5 (supplementary figure also shows
exploratory s1), iteration 1500, Test 200 words, common 11-dimension rating.
The plotted metric is the mean Pearson r on the 7 dimensions that were not
trained in SM reduced (unsel7).

Reads the saved table phase2b/analysis/experimental/rating_old_new_sm11_test.csv
only. No training or inference.
Writes only under manuscript_figures/figure2_transfer_unselected/.
"""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_figure2")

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
SRC = P2B / "analysis" / "experimental" / "rating_old_new_sm11_test.csv"
FIG_DIR = HERE / "figures"
TAB_DIR = HERE / "tables"

SEEDS = ["s2", "s3", "s4", "s5"]
ALL_SEEDS = ["s1"] + SEEDS
ITERATION = 1500
SUBSET = "unsel7"
SEED_COLOR = {"s2": "#0072B2", "s3": "#D55E00", "s4": "#009E73", "s5": "#CC79A7"}
MEAN_COLOR = "#222222"
BASELINE_STYLE = {"color": "#333333", "ls": (0, (1.2, 1.6)), "lw": 2.0}

# Same group order and labels as manuscript Figure 1.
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
PANELS = [
    ("A", "new", "Unified rating prompt"),
    ("B", "old", "Original rating prompt"),
]
SEED_OFFSET = {"s2": -0.21, "s3": -0.11, "s4": -0.01, "s5": 0.09}
SEED_OFFSET_S1 = {"s1": -0.31, "s2": -0.21, "s3": -0.11, "s4": -0.01, "s5": 0.09}
SUMMARY_OFFSET = 0.25

# Audited manuscript values, 4 decimal places. unsel7, not all11.
AUDIT_4DP = {
    ("new", "baseline"): 0.1401,
    ("new", "sm_reduced"): 0.2448,
    ("new", "shuffled_reduced"): 0.1932,
    ("old", "baseline"): 0.4189,
    ("old", "sm_reduced"): 0.4383,
    ("old", "shuffled_reduced"): 0.4052,
}
# 11-dimension Baseline values that must not be used as the unsel7 reference.
ALL11_BASELINE = {"new": 0.12292725357807277, "old": 0.3990976069650612}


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
        part = part[part[k] == v]
    if len(part) != 1:
        raise SystemExit(f"expected exactly one row for {keys}, got {len(part)}")
    return part.iloc[0]


def load_table():
    df = pd.read_csv(SRC)
    need = {"seed", "model", "iteration", "prompt", "subset", "mean_dim_pearson",
            "n_valid_cells", "cell_valid_rate", "n_dims_corr_undefined"}
    missing = need - set(df.columns)
    if missing:
        raise SystemExit(f"missing columns: {sorted(missing)}")
    return df


def load_values(df):
    seed_rows, base_rows, all11_rows = [], [], []
    cols = ["n_items", "n_valid_cells", "cell_valid_rate", "mean_dim_pearson",
            "n_dims_corr_undefined"]
    for prompt, _ in (("new", None), ("old", None)):
        b = one_row(df, seed="shared", model="baseline", iteration=0,
                    prompt=prompt, subset=SUBSET)
        all11 = one_row(df, seed="shared", model="baseline", iteration=0,
                        prompt=prompt, subset="all11")
        if abs(float(b.mean_dim_pearson) - float(all11.mean_dim_pearson)) < 1e-9:
            raise SystemExit(f"{prompt}: unsel7 Baseline equals all11 Baseline")
        if abs(float(all11.mean_dim_pearson) - ALL11_BASELINE[prompt]) > 1e-9:
            raise SystemExit(f"{prompt}: unexpected all11 Baseline {all11.mean_dim_pearson}")
        base_rows.append({
            "prompt": prompt, "condition": "baseline", "seed": "shared",
            "iteration": 0, "subset": SUBSET,
            **{c: b[c] for c in cols},
            "all11_mean_dim_pearson": float(all11.mean_dim_pearson),
            "source": str(SRC.relative_to(ROOT)),
        })
        all11_rows.append({
            "prompt": prompt, "subset": "all11",
            "mean_dim_pearson": float(all11.mean_dim_pearson),
        })
        for seed in ALL_SEEDS:
            for cond in CONDITIONS:
                r = one_row(df, seed=seed, model=cond, iteration=ITERATION,
                            prompt=prompt, subset=SUBSET)
                seed_rows.append({
                    "prompt": prompt, "condition": cond, "seed": seed,
                    "iteration": ITERATION, "subset": SUBSET,
                    **{c: r[c] for c in cols},
                    "source": str(SRC.relative_to(ROOT)),
                })
    seed_df = pd.DataFrame(seed_rows)
    base_df = pd.DataFrame(base_rows)
    for frame in (seed_df, base_df):
        for c in ("n_items", "n_valid_cells", "n_dims_corr_undefined"):
            frame[c] = frame[c].astype(int)
    return seed_df, base_df, pd.DataFrame(all11_rows)


def summarize(seed_df, seeds):
    rows = []
    part0 = seed_df[seed_df.seed.isin(seeds)]
    for (prompt, cond), part in part0.groupby(["prompt", "condition"], sort=False):
        if sorted(part.seed) != sorted(seeds):
            raise SystemExit(f"{prompt} {cond}: seeds {sorted(part.seed)}")
        v = part.mean_dim_pearson.to_numpy(float)
        rows.append({
            "prompt": prompt, "condition": cond, "n_seeds": len(part),
            "mean_dim_pearson_mean": float(v.mean()),
            "mean_dim_pearson_sd": float(v.std(ddof=1)),
            "mean_dim_pearson_min": float(v.min()),
            "mean_dim_pearson_max": float(v.max()),
            "n_valid_cells_min": int(part.n_valid_cells.min()),
            "n_valid_cells_max": int(part.n_valid_cells.max()),
            "cell_valid_rate_min": float(part.cell_valid_rate.min()),
            "n_dims_corr_undefined_max": int(part.n_dims_corr_undefined.max()),
        })
    return pd.DataFrame(rows)


def plot_values_long(seed_df, base_df, summ, seeds, figure_id):
    rows = []
    for panel, prompt, _ in PANELS:
        part = seed_df[(seed_df.prompt == prompt) & (seed_df.seed.isin(seeds))]
        for _, r in part.iterrows():
            rows.append({
                "figure": figure_id, "panel": panel, "prompt": prompt,
                "metric": "mean_dim_pearson", "subset": SUBSET,
                "condition": r.condition, "element": "seed", "seed": r.seed,
                "value": r.mean_dim_pearson, "n_valid_cells": r.n_valid_cells,
                "n_dims_corr_undefined": r.n_dims_corr_undefined, "source": r.source,
            })
        s_part = summ[summ.prompt == prompt]
        for _, r in s_part.iterrows():
            for stat in ("mean", "sd"):
                rows.append({
                    "figure": figure_id, "panel": panel, "prompt": prompt,
                    "metric": "mean_dim_pearson", "subset": SUBSET,
                    "condition": r.condition, "element": f"seed_{stat}",
                    "seed": "s2-s5", "value": r[f"mean_dim_pearson_{stat}"],
                    "n_valid_cells": np.nan, "n_dims_corr_undefined": np.nan,
                    "source": "computed from confirmatory seed rows (SD: ddof=1)",
                })
        b = base_df[base_df.prompt == prompt].iloc[0]
        rows.append({
            "figure": figure_id, "panel": panel, "prompt": prompt,
            "metric": "mean_dim_pearson", "subset": SUBSET,
            "condition": "baseline", "element": "baseline_reference",
            "seed": "shared", "value": b.mean_dim_pearson,
            "n_valid_cells": b.n_valid_cells,
            "n_dims_corr_undefined": b.n_dims_corr_undefined, "source": b.source,
        })
    out = pd.DataFrame(rows)
    out["n_valid_cells"] = out["n_valid_cells"].astype("Int64")
    out["n_dims_corr_undefined"] = out["n_dims_corr_undefined"].astype("Int64")
    return out


def audit_check(summ, base_df):
    ra = pd.read_csv(AUDIT / "results_audit.csv", dtype=str).set_index("id")
    s = summ.set_index(["prompt", "condition"])
    b = base_df.set_index("prompt")
    rows = []

    def add(src, item, ours, ref, tol, note=""):
        rows.append({
            "audit_source": src, "item": item, "figure_value": ours,
            "audit_value": ref, "abs_diff": abs(ours - ref), "tolerance": tol,
            "match": abs(ours - ref) <= tol, "note": note,
        })

    exact = [
        ("R12", "new", "baseline", float(ra.loc["R12", "exact_value"])),
        ("R14", "new", "sm_reduced", float(ra.loc["R14", "exact_value"])),
        ("R15", "new", "shuffled_reduced", float(ra.loc["R15", "exact_value"])),
        ("R19", "old", "baseline", float(ra.loc["R19", "exact_value"])),
        ("R16", "old", "sm_reduced", float(ra.loc["R16", "exact_value"])),
        ("R17", "old", "shuffled_reduced", float(ra.loc["R17", "exact_value"])),
    ]
    for rid, prompt, cond, ref in exact:
        ours = (float(b.loc[prompt, "mean_dim_pearson"]) if cond == "baseline"
                else float(s.loc[(prompt, cond), "mean_dim_pearson_mean"]))
        add(f"results_audit.csv {rid}", f"{prompt} unsel7 {cond}", ours, ref, 1e-9)

    for (prompt, cond), ref4 in AUDIT_4DP.items():
        ours = (float(b.loc[prompt, "mean_dim_pearson"]) if cond == "baseline"
                else float(s.loc[(prompt, cond), "mean_dim_pearson_mean"]))
        add("user-specified 4 d.p.", f"{prompt} unsel7 {cond} rounded to 4 d.p.",
            round(ours, 4), ref4, 0)

    for prompt, all11 in ALL11_BASELINE.items():
        ours = float(b.loc[prompt, "mean_dim_pearson"])
        rows.append({
            "audit_source": "unsel7 vs all11 Baseline",
            "item": f"{prompt} unsel7 Baseline is not all11 Baseline",
            "figure_value": ours, "audit_value": all11,
            "abs_diff": abs(ours - all11), "tolerance": 0,
            "match": abs(ours - all11) > 1e-4,
            "note": "must differ; all11 is not the Figure 2 reference",
        })
        add(f"results_audit.csv R{'13' if prompt == 'new' else '18'}",
            f"{prompt} all11 Baseline (not plotted)",
            float(b.loc[prompt, "all11_mean_dim_pearson"]), all11, 1e-9,
            note="recorded only to confirm it was not used as the unsel7 reference")

    return pd.DataFrame(rows)


def one_seed(summ, prompt, cond):
    return float(summ[(summ.prompt == prompt) & (summ.condition == cond)]
                 .mean_dim_pearson_mean.iloc[0])


def audit_check_full(summ, base_df, seed_df):
    aud = audit_check(summ, base_df)
    rows = aud.to_dict("records")
    s1 = seed_df[seed_df.seed == "s1"]
    sm = float(s1[(s1.prompt == "new") & (s1.condition == "sm_reduced")].mean_dim_pearson.iloc[0])
    sh = float(s1[(s1.prompt == "new") & (s1.condition == "shuffled_reduced")].mean_dim_pearson.iloc[0])
    rows.append({
        "audit_source": "results_audit.csv R20",
        "item": "s1 new unsel7: shuffled_reduced > sm_reduced",
        "figure_value": f"sm_reduced={sm:.10f}; shuffled_reduced={sh:.10f}",
        "audit_value": "s1 SM reduced 0.2499002404; shuffled 0.2578916377",
        "abs_diff": np.nan, "tolerance": np.nan,
        "match": abs(sm - 0.2499002404) < 1e-9 and abs(sh - 0.2578916377) < 1e-9 and sh > sm,
        "note": "qualitative; supplementary figure only",
    })
    return pd.DataFrame(rows)


def limits(values, pad_frac=0.06):
    lo, hi = float(np.min(values)), float(np.max(values))
    pad = pad_frac * (hi - lo)
    return lo - pad, hi + pad


def ylim_from(seed_df, base_df, summ, seeds):
    vals = [0.0]
    vals.extend(seed_df[seed_df.seed.isin(seeds)].mean_dim_pearson.to_numpy(float))
    vals.extend(base_df.mean_dim_pearson.to_numpy(float))
    vals.extend((summ.mean_dim_pearson_mean - summ.mean_dim_pearson_sd).to_numpy(float))
    vals.extend((summ.mean_dim_pearson_mean + summ.mean_dim_pearson_sd).to_numpy(float))
    lo, hi = limits(vals)
    return (min(-0.1, np.floor(lo * 10) / 10), np.ceil(hi * 10) / 10)


def draw_row(axes, seed_df, summ, base_df, prompt, ylim, seeds, offsets, show_s1):
    base = float(base_df[base_df.prompt == prompt].mean_dim_pearson.iloc[0])
    part_seed = seed_df[seed_df.prompt == prompt]
    part_sum = summ[summ.prompt == prompt]
    for ax, (_, title, conds) in zip(axes, GROUPS):
        ax.axhline(base, zorder=1, **BASELINE_STYLE)
        ax.axhline(0, color="#BBBBBB", lw=0.9, zorder=0)
        for i, cond in enumerate(conds):
            part = part_seed[part_seed.condition == cond]
            for _, r in part.iterrows():
                if r.seed not in seeds:
                    continue
                if r.seed == "s1":
                    ax.scatter(i + offsets[r.seed], r.mean_dim_pearson, s=58,
                               facecolors="none", edgecolors="#000000",
                               linewidths=1.2, zorder=3)
                else:
                    ax.scatter(i + offsets[r.seed], r.mean_dim_pearson, s=58,
                               color=SEED_COLOR[r.seed], edgecolors="white",
                               linewidths=0.6, zorder=3)
            srow = part_sum[part_sum.condition == cond].iloc[0]
            m, sd = srow.mean_dim_pearson_mean, srow.mean_dim_pearson_sd
            x = i + SUMMARY_OFFSET
            ax.errorbar(x, m, yerr=sd, fmt="none", ecolor=MEAN_COLOR, elinewidth=1.6,
                        capsize=4.5, capthick=1.6, zorder=4)
            ax.plot([x - 0.09, x + 0.09], [m, m], color=MEAN_COLOR, lw=2.6, zorder=5,
                    solid_capstyle="butt")
        left = -0.62 if show_s1 else -0.55
        ax.set_xlim(left, len(conds) - 0.45)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels([LABEL[c] for c in conds])
        ax.tick_params(axis="x", length=0, pad=6)
        ax.set_ylim(*ylim)
        ax.set_title(title, pad=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.spines["left"].set_visible(False)


def make_figure(seed_df, summ, base_df, ylim, seeds, offsets, show_s1):
    apply_style()
    widths = [2.2, 2.2, 1.6, 1.6]
    fig = plt.figure(figsize=(7.4, 8.6))
    outer = fig.add_gridspec(2, 1, hspace=0.66, left=0.16, right=0.985, top=0.88, bottom=0.16)
    rows = []
    for k in range(2):
        gs = outer[k].subgridspec(1, 4, width_ratios=widths, wspace=0.22)
        axs = [fig.add_subplot(gs[0, 0])]
        axs += [fig.add_subplot(gs[0, j], sharey=axs[0]) for j in range(1, 4)]
        rows.append(axs)

    for axs, (_, prompt, _) in zip(rows, PANELS):
        draw_row(axs, seed_df, summ, base_df, prompt, ylim, seeds, offsets, show_s1)
        axs[0].set_ylabel("Mean Pearson r across\n7 dimensions not trained\nin SM reduced")
        axs[0].set_yticks(np.arange(-1.0, 1.0 + 1e-9, 0.2).round(1))
        axs[0].set_ylim(*ylim)

    for axs, letter, text in ((rows[0], "A", "Unified rating prompt"),
                              (rows[1], "B", "Original rating prompt")):
        pos = axs[0].get_position()
        fig.text(0.01, pos.y1 + 0.068, letter, fontsize=17, fontweight="bold", va="bottom")
        fig.text(0.055, pos.y1 + 0.0695, text, fontsize=13.5, va="bottom")

    seeds_handles = []
    if show_s1:
        seeds_handles.append(plt.Line2D([0], [0], marker="o", lw=0, markerfacecolor="none",
                                        markeredgecolor="#000000", markeredgewidth=1.2,
                                        markersize=9, label="Seed s1 (exploratory)"))
    for s in SEEDS:
        seeds_handles.append(plt.Line2D([0], [0], marker="o", lw=0, color=SEED_COLOR[s],
                                        markeredgecolor="white", markersize=9,
                                        label=f"Seed {s}"))
    seeds_handles.append(plt.Line2D([0], [0], color=MEAN_COLOR, lw=1.6, marker="_",
                                    markersize=14, markeredgewidth=2.6, label="Mean ± SD"))
    refs = [plt.Line2D([0], [0], label="Baseline (no fine-tuning)", **BASELINE_STYLE)]
    ncol = 6 if show_s1 else 5
    fig.legend(handles=seeds_handles, loc="lower center", ncol=ncol, frameon=False,
               bbox_to_anchor=(0.55, 0.045), columnspacing=1.0, handlelength=1.4,
               handletextpad=0.35)
    fig.legend(handles=refs, loc="lower center", ncol=1, frameon=False,
               bbox_to_anchor=(0.55, 0.0), columnspacing=1.6, handlelength=2.4,
               handletextpad=0.5)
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
    df = load_table()
    seed_df, base_df, all11_df = load_values(df)
    summ = summarize(seed_df, SEEDS)
    summ_s1s5 = summarize(seed_df, ALL_SEEDS)

    seed_df.to_csv(TAB_DIR / "figure2_seed_metrics.csv", index=False, float_format="%.10f")
    base_out = base_df.copy()
    base_out.to_csv(TAB_DIR / "figure2_baseline_unsel7.csv", index=False, float_format="%.10f")
    all11_df.to_csv(TAB_DIR / "figure2_baseline_all11_not_plotted.csv", index=False,
                    float_format="%.10f")

    ref = base_df[["prompt", "mean_dim_pearson", "n_valid_cells"]].rename(columns={
        "mean_dim_pearson": "baseline_unsel7_mean_dim_pearson",
        "n_valid_cells": "baseline_n_valid_cells",
    })
    summ.merge(ref, on="prompt").to_csv(TAB_DIR / "figure2_condition_summary.csv",
                                        index=False, float_format="%.10f")
    plot_values_long(seed_df, base_df, summ, SEEDS, "main").to_csv(
        TAB_DIR / "figure2_plot_values.csv", index=False, float_format="%.10f")
    plot_values_long(seed_df, base_df, summ, ALL_SEEDS, "supplement_s1").to_csv(
        TAB_DIR / "figure2_plot_values_with_s1.csv", index=False, float_format="%.10f")

    aud = audit_check_full(summ, base_df, seed_df)
    aud.to_csv(TAB_DIR / "figure2_manuscript_audit_check.csv", index=False, float_format="%.10f")

    # Shared y-limits for both panels; include s1 so the supplementary figure can
    # use the same range if desired. Main figure uses the same limits.
    ylim = ylim_from(seed_df, base_df, summ, ALL_SEEDS)

    fig = make_figure(seed_df, summ, base_df, ylim, SEEDS, SEED_OFFSET, show_s1=False)
    save_figure(fig, FIG_DIR / "figure2_transfer_unselected")
    fig_s = make_figure(seed_df, summ, base_df, ylim, ALL_SEEDS, SEED_OFFSET_S1, show_s1=True)
    save_figure(fig_s, FIG_DIR / "figure2_transfer_unselected_with_s1")

    print(f"manuscript_audit checks: {int(aud.match.sum())}/{len(aud)} match")
    print(f"shared ylim: {ylim}")
    print("unsel7 Baseline new/old:",
          float(base_df[base_df.prompt == "new"].mean_dim_pearson.iloc[0]),
          float(base_df[base_df.prompt == "old"].mean_dim_pearson.iloc[0]))
    print("s2-s5 means new SM/Shuffled reduced:",
          one_seed(summ, "new", "sm_reduced"), one_seed(summ, "new", "shuffled_reduced"))
    print("s2-s5 means old SM/Shuffled reduced:",
          one_seed(summ, "old", "sm_reduced"), one_seed(summ, "old", "shuffled_reduced"))
    if not aud.match.all():
        raise SystemExit("mismatch found; see tables/figure2_manuscript_audit_check.csv")
    # Keep s1-s5 summary available for the report, not plotted as the mean.
    summ_s1s5.to_csv(TAB_DIR / "figure2_condition_summary_s1_s5_not_plotted.csv",
                     index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
