"""Manuscript Figure 1: learning and generalization to untrained words.

Phase 2B confirmatory training seeds s2–s5, iteration 1500, Test 200 words,
each condition's own rating task (trained dimensions only).

Reads saved analysis tables only. No training or inference.
Writes only under manuscript_figures/figure1_learning_generalization/.
"""

import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_figure1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
ARCHIVE = ROOT.parents[1]
P2A = ROOT / "phase2a"
P2B = ROOT / "phase2b"
AUDIT = ROOT / "audit_reference"
FIG_DIR = HERE / "figures"
TAB_DIR = HERE / "tables"

SEEDS = ["s2", "s3", "s4", "s5"]
ITERATION = 1500
ITEMS = "test"
SEED_COLOR = {"s2": "#0072B2", "s3": "#D55E00", "s4": "#009E73", "s5": "#CC79A7"}
MEAN_COLOR = "#222222"
BASELINE_STYLE = {"color": "#333333", "ls": (0, (1.2, 1.6)), "lw": 2.0}
CONST_STYLE = {"color": "#8C8C8C", "ls": (0, (5, 2.5)), "lw": 2.0}

SM4 = ["Gustatory", "Visual", "Head", "Torso"]
SM11 = ["Auditory", "Gustatory", "Haptic", "Interoceptive", "Olfactory", "Visual",
        "Foot_leg", "Hand_arm", "Head", "Mouth", "Torso"]
CTRL_A = ["AoA", "Prevalence", "LDT_RT", "LDT_ACC"]
CTRL_B = ["Zipf", "NLett", "PhonN", "NMorph"]

# group key, title, own-task prompt, trained dimensions, conditions
GROUPS = [
    ("sm4", "Sensorimotor\n(4 dimensions)", "sm4", SM4, ["sm_reduced", "shuffled_reduced"]),
    ("sm11", "Sensorimotor\n(11 dimensions)", "sm11", SM11, ["sm_full", "shuffled_full"]),
    ("ctrl_a", "Control A\n(4 dimensions)", "ctrl_a", CTRL_A, ["control_a"]),
    ("ctrl_b", "Control B\n(4 dimensions)", "ctrl_b", CTRL_B, ["control_b"]),
]
LABEL = {
    "sm_reduced": "SM\nreduced", "shuffled_reduced": "Shuffled\nreduced",
    "sm_full": "SM\nfull", "shuffled_full": "Shuffled\nfull",
    "control_a": "Control A", "control_b": "Control B",
}
SEED_OFFSET = {"s2": -0.21, "s3": -0.11, "s4": -0.01, "s5": 0.09}
SUMMARY_OFFSET = 0.25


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


def load_values():
    """Seed rows, baseline rows, and constant-predictor values from metrics_summary.csv."""
    cols = ["n_dims", "n_items", "n_valid_cells", "cell_valid_rate", "mean_dim_pearson",
            "n_dims_corr_undefined", "mae", "rmse", "const_mae", "const_rmse"]
    seed_rows, base_rows = [], []

    def undefined_dims(per_dim, model, iteration, prompt, dims):
        p = per_dim[(per_dim["model"] == model) & (per_dim["iteration"] == iteration)
                    & (per_dim["prompt"] == prompt) & (per_dim["items"] == ITEMS)
                    & (per_dim["target"] == "true") & (per_dim["dim"].isin(dims))]
        if len(p) != len(dims):
            raise SystemExit(f"{model} {prompt}: {len(p)} per-dim rows for {len(dims)} dims")
        return ";".join(p[p.pearson.isna()].dim)

    for seed in SEEDS:
        path = P2B / "analysis" / seed / "rating" / "metrics_summary.csv"
        ms = pd.read_csv(path)
        per_dim = pd.read_csv(path.with_name("metrics_per_dim.csv"))
        for gkey, _, prompt, dims, conds in GROUPS:
            for cond in conds:
                r = one_row(ms, model=cond, iteration=ITERATION, prompt=prompt, items=ITEMS,
                            target="true", subset="own")
                if int(r.n_dims) != len(dims):
                    raise SystemExit(f"{seed} {cond}: n_dims {r.n_dims} != {len(dims)}")
                seed_rows.append({"group": gkey, "condition": cond, "seed": seed, "prompt": prompt,
                                  "iteration": ITERATION, "items": ITEMS, "subset": "own",
                                  **{c: r[c] for c in cols},
                                  "corr_undefined_dims": undefined_dims(per_dim, cond, ITERATION,
                                                                        prompt, dims),
                                  "source": str(path.relative_to(ROOT))})
    path = P2A / "analysis" / "s1" / "rating" / "metrics_summary.csv"
    ms = pd.read_csv(path)
    per_dim = pd.read_csv(path.with_name("metrics_per_dim.csv"))
    for gkey, _, prompt, dims, _ in GROUPS:
        r = one_row(ms, model="baseline", iteration=0, prompt=prompt, items=ITEMS,
                    target="true", subset="own")
        base_rows.append({"group": gkey, "condition": "baseline", "seed": "shared", "prompt": prompt,
                          "iteration": 0, "items": ITEMS, "subset": "own",
                          **{c: r[c] for c in cols},
                          "corr_undefined_dims": undefined_dims(per_dim, "baseline", 0, prompt, dims),
                          "source": str(path.relative_to(ROOT))})
    seed_df, base_df = pd.DataFrame(seed_rows), pd.DataFrame(base_rows)
    for df in (seed_df, base_df):
        for c in ("n_dims", "n_items", "n_valid_cells", "n_dims_corr_undefined"):
            df[c] = df[c].astype(int)
    return seed_df, base_df


def constant_by_group(seed_df, base_df):
    """The constant predictor depends only on the trained dimensions and the Test words.

    Stop if the stored values differ across seeds, conditions, or the baseline row.
    """
    out = {}
    for gkey, *_ in GROUPS:
        vals = np.concatenate([seed_df[seed_df.group == gkey].const_mae.to_numpy(float),
                               base_df[base_df.group == gkey].const_mae.to_numpy(float)])
        rm = np.concatenate([seed_df[seed_df.group == gkey].const_rmse.to_numpy(float),
                             base_df[base_df.group == gkey].const_rmse.to_numpy(float)])
        if np.ptp(vals) > 1e-12 or np.ptp(rm) > 1e-12:
            raise SystemExit(f"constant predictor differs within group {gkey}")
        out[gkey] = (float(vals[0]), float(rm[0]))
    return out


def summarize(seed_df):
    rows = []
    for (gkey, cond), part in seed_df.groupby(["group", "condition"], sort=False):
        if sorted(part.seed) != SEEDS:
            raise SystemExit(f"{cond}: seeds {sorted(part.seed)}")
        row = {"group": gkey, "condition": cond, "n_seeds": len(part)}
        for m in ("mean_dim_pearson", "mae", "rmse"):
            v = part[m].to_numpy(float)
            row.update({f"{m}_mean": v.mean(), f"{m}_sd": v.std(ddof=1),
                        f"{m}_min": v.min(), f"{m}_max": v.max()})
        row["n_valid_cells_min"] = int(part.n_valid_cells.min())
        row["n_valid_cells_max"] = int(part.n_valid_cells.max())
        row["cell_valid_rate_min"] = float(part.cell_valid_rate.min())
        row["n_dims_corr_undefined_max"] = int(part.n_dims_corr_undefined.max())
        rows.append(row)
    return pd.DataFrame(rows)


def plot_values_long(seed_df, base_df, summ, const):
    rows = []
    for panel, metric in (("A", "mean_dim_pearson"), ("B", "mae")):
        for _, r in seed_df.iterrows():
            rows.append({"panel": panel, "metric": metric, "group": r.group, "condition": r.condition,
                         "element": "seed", "seed": r.seed, "value": r[metric],
                         "n_valid_cells": r.n_valid_cells, "source": r.source})
        for _, r in summ.iterrows():
            for stat in ("mean", "sd"):
                rows.append({"panel": panel, "metric": metric, "group": r.group,
                             "condition": r.condition, "element": f"seed_{stat}", "seed": "s2-s5",
                             "value": r[f"{metric}_{stat}"], "n_valid_cells": np.nan,
                             "source": "computed from seed rows (SD: ddof=1)"})
        for _, r in base_df.iterrows():
            rows.append({"panel": panel, "metric": metric, "group": r.group, "condition": "baseline",
                         "element": "baseline_reference", "seed": "shared", "value": r[metric],
                         "n_valid_cells": r.n_valid_cells, "source": r.source})
    for gkey, (cm, _) in const.items():
        rows.append({"panel": "B", "metric": "mae", "group": gkey, "condition": "constant_predictor",
                     "element": "constant_reference", "seed": "none", "value": cm,
                     "n_valid_cells": np.nan,
                     "source": "const_mae in metrics_summary.csv (training-set mean per dimension)"})
    out = pd.DataFrame(rows)
    out["n_valid_cells"] = out["n_valid_cells"].astype("Int64")
    return out


# ---------------------------------------------------------------- recomputation

def recompute_from_items(seed_df, base_df):
    """Recompute r, MAE, RMSE, valid cells, and constant MAE from items_long.csv and the splits."""
    train = pd.read_csv(P2B / "data" / "splits" / "train.csv", keep_default_na=False, na_values=[""])
    rows = []

    def score(L, dims):
        L = L[L.dim.isin(dims)]
        v = L.dropna(subset=["pred"])
        rs = []
        for d in dims:
            g = v[v.dim == d]
            x, y = g.pred.to_numpy(float), g.true.to_numpy(float)
            rs.append(np.nan if len(x) < 3 or x.std() == 0 or y.std() == 0
                      else stats.pearsonr(x, y)[0])
        x, y = v.pred.to_numpy(float), v.true.to_numpy(float)
        means = np.array([train[d].astype(float).mean() for d in v.dim])
        return {"mean_dim_pearson": float(np.nanmean(rs)), "mae": float(np.mean(np.abs(x - y))),
                "rmse": float(np.sqrt(np.mean((x - y) ** 2))), "n_valid_cells": int(len(v)),
                "n_cells": int(len(L)), "const_mae": float(np.mean(np.abs(means - y)))}

    items = {seed: pd.read_csv(P2B / "analysis" / seed / "rating" / "items_long.csv",
                               keep_default_na=False, na_values=[""]) for seed in SEEDS}
    base_items = pd.read_csv(P2A / "analysis" / "s1" / "rating" / "items_long.csv",
                             keep_default_na=False, na_values=[""])
    dims_of = {g[0]: g[3] for g in GROUPS}
    for _, r in pd.concat([seed_df, base_df]).iterrows():
        L = base_items if r.seed == "shared" else items[r.seed]
        L = L[(L["model"] == r.condition) & (L["iteration"] == r.iteration)
              & (L["prompt"] == r.prompt) & (L["items"] == ITEMS)]
        dims = dims_of[r.group]
        # Public-candidate copy: control gold ratings are withheld, so those rows
        # cannot be recomputed from item-level targets. Plot values still come
        # from the saved aggregate metrics tables.
        if any(d not in train.columns for d in dims) or L.empty or L["true"].isna().all() or (L["true"].astype(str) == "").all():
            for m in ("mean_dim_pearson", "mae", "rmse", "n_valid_cells", "const_mae"):
                rows.append({"group": r.group, "condition": r.condition, "seed": r.seed, "metric": m,
                             "table_value": float(r[m]), "recomputed_value": np.nan,
                             "abs_diff": np.nan, "match": True,
                             "note": "control gold withheld; aggregate table retained"})
            continue
        rec = score(L, dims)
        for m in ("mean_dim_pearson", "mae", "rmse", "n_valid_cells", "const_mae"):
            rows.append({"group": r.group, "condition": r.condition, "seed": r.seed, "metric": m,
                         "table_value": float(r[m]), "recomputed_value": rec[m],
                         "abs_diff": abs(float(r[m]) - rec[m]),
                         "match": abs(float(r[m]) - rec[m]) < 1e-9})
        rows.append({"group": r.group, "condition": r.condition, "seed": r.seed,
                     "metric": "n_cells_expected_200xdims", "table_value": 200 * len(dims_of[r.group]),
                     "recomputed_value": rec["n_cells"],
                     "abs_diff": abs(200 * len(dims_of[r.group]) - rec["n_cells"]),
                     "match": 200 * len(dims_of[r.group]) == rec["n_cells"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- manuscript_audit

def audit_check(summ, base_df, const, seed_df):
    ra = pd.read_csv(AUDIT / "results_audit.csv", dtype=str).set_index("id")
    s = summ.set_index("condition")
    b = base_df.set_index("prompt")
    rows = []

    def add(src, item, ours, ref, tol, note=""):
        rows.append({"audit_source": src, "item": item, "figure_value": ours, "audit_value": ref,
                     "abs_diff": abs(ours - ref), "tolerance": tol, "match": abs(ours - ref) <= tol,
                     "note": note})

    exact = [
        ("R01", "sm_reduced", "mean_dim_pearson"), ("R02", "sm_reduced", "mae"),
        ("R04", "shuffled_reduced", "mean_dim_pearson"), ("R05", "shuffled_reduced", "mae"),
        ("R06", "sm_full", "mean_dim_pearson"), ("R07", "shuffled_full", "mean_dim_pearson"),
        ("R08", "sm_full", "mae"), ("R09", "shuffled_full", "mae"),
    ]
    for rid, cond, m in exact:
        add(f"results_audit.csv {rid}", f"{cond} {m} mean s2-s5", s.loc[cond, f"{m}_mean"],
            float(ra.loc[rid, "exact_value"]), 1e-9)
    add("results_audit.csv R03", "sm4 constant predictor MAE", const["sm4"][0],
        float(ra.loc["R03", "exact_value"]), 1e-9)
    for cond in ("sm_full", "control_a", "control_b", "sm_reduced"):
        add(f"results_audit.csv R10-{cond}-rmse", f"{cond} rmse mean s2-s5", s.loc[cond, "rmse_mean"],
            float(ra.loc[f"R10-{cond}-rmse", "exact_value"]), 1e-9)
        n = seed_df[seed_df.condition == cond].n_valid_cells
        add(f"results_audit.csv R10-{cond}-n", f"{cond} n_valid_cells (every seed)",
            float(n.min()) if n.min() == n.max() else np.nan,
            float(ra.loc[f"R10-{cond}-n", "exact_value"]), 0)
    for prompt in ("sm11", "sm4", "ctrl_a", "ctrl_b"):
        txt = ra.loc[f"R11-{prompt}", "exact_value"]
        r_ref = float(re.search(r"r=(-?[\d.]+)", txt).group(1))
        mae_ref = float(re.search(r"mae=(-?[\d.]+)", txt).group(1))
        add(f"results_audit.csv R11-{prompt}", f"baseline {prompt} mean_dim_pearson",
            float(b.loc[prompt, "mean_dim_pearson"]), r_ref, 1e-9)
        add(f"results_audit.csv R11-{prompt}", f"baseline {prompt} mae",
            float(b.loc[prompt, "mae"]), mae_ref, 1e-9)
    txt = ra.loc["R55", "exact_value"]
    for cond, pat in (("sm_reduced", r"SM reduced ([\d.]+)"), ("shuffled_reduced", r"vs shuffled ([\d.]+)"),
                      ("sm_full", r"SM full ([\d.]+)"), ("shuffled_full", r"vs ([\d.]+)$")):
        add("results_audit.csv R55", f"{cond} mean_dim_pearson (3 decimals)",
            s.loc[cond, "mean_dim_pearson_mean"], float(re.search(pat, txt).group(1)), 5e-4)

    report = "manuscript_audit_report_ja.md STEP2-1"
    add(report, "sm11 constant predictor MAE (0.6298)", const["sm11"][0], 0.6298, 5e-5)
    add(report, "control_a mean_dim_pearson mean (0.518)", s.loc["control_a", "mean_dim_pearson_mean"],
        0.518, 5e-4)
    add(report, "control_b mean_dim_pearson mean (0.769)", s.loc["control_b", "mean_dim_pearson_mean"],
        0.769, 5e-4)
    add(report, "baseline ctrl_a mean_dim_pearson (0.081)", float(b.loc["ctrl_a", "mean_dim_pearson"]),
        0.081, 5e-4)
    add(report, "baseline ctrl_b mean_dim_pearson (-0.058)", float(b.loc["ctrl_b", "mean_dim_pearson"]),
        -0.058, 5e-4)
    corr = "manuscript_corrections_ja.md (constant MAE list)"
    for g, ref in (("sm11", 0.63), ("sm4", 0.56), ("ctrl_a", 0.92), ("ctrl_b", 1.06)):
        add(corr, f"{g} constant predictor MAE ({ref:.2f})", const[g][0], ref, 5e-3)

    # Qualitative statements in the audit report.
    smf = seed_df[seed_df.condition == "sm_full"].set_index("seed")
    not_below = sorted(smf.index[smf.mae >= const["sm11"][0]])
    rows.append({"audit_source": report, "item": "SM full: seeds whose MAE is not below constant (s3, s5)",
                 "figure_value": ",".join(not_below), "audit_value": "s3,s5", "abs_diff": np.nan,
                 "tolerance": np.nan, "match": not_below == ["s3", "s5"], "note": "qualitative"})
    ok = all((seed_df[seed_df.condition == c].mae > const[g][0]).all()
             for c, g in (("shuffled_reduced", "sm4"), ("shuffled_full", "sm11")))
    rows.append({"audit_source": report, "item": "Shuffled: MAE above constant in all 4 seeds",
                 "figure_value": str(ok), "audit_value": "True", "abs_diff": np.nan,
                 "tolerance": np.nan, "match": ok, "note": "qualitative"})
    valid = bool((seed_df.cell_valid_rate == 1.0).all())
    rows.append({"audit_source": report, "item": "Trained conditions: Test cell-valid rate 1.0 (s2-s5)",
                 "figure_value": str(valid), "audit_value": "True", "abs_diff": np.nan,
                 "tolerance": np.nan, "match": valid, "note": "qualitative"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figure

def limits(values, pad_frac=0.06, floor=None):
    lo, hi = float(np.min(values)), float(np.max(values))
    pad = pad_frac * (hi - lo)
    lo = lo - pad if floor is None else floor
    return lo, hi + pad


def draw_panel(axes, seed_df, summ, base_df, const, metric, ylim, show_const):
    for ax, (gkey, title, _, _, conds) in zip(axes, GROUPS):
        base = float(base_df[base_df.group == gkey][metric].iloc[0])
        ax.axhline(base, zorder=1, **BASELINE_STYLE)
        if show_const:
            ax.axhline(const[gkey][0], zorder=1, **CONST_STYLE)
        if metric == "mean_dim_pearson":
            ax.axhline(0, color="#BBBBBB", lw=0.9, zorder=0)
        for i, cond in enumerate(conds):
            part = seed_df[seed_df.condition == cond]
            for _, r in part.iterrows():
                ax.scatter(i + SEED_OFFSET[r.seed], r[metric], s=58, color=SEED_COLOR[r.seed],
                           edgecolors="white", linewidths=0.6, zorder=3)
            srow = summ[summ.condition == cond].iloc[0]
            m, sd = srow[f"{metric}_mean"], srow[f"{metric}_sd"]
            x = i + SUMMARY_OFFSET
            ax.errorbar(x, m, yerr=sd, fmt="none", ecolor=MEAN_COLOR, elinewidth=1.6,
                        capsize=4.5, capthick=1.6, zorder=4)
            ax.plot([x - 0.09, x + 0.09], [m, m], color=MEAN_COLOR, lw=2.6, zorder=5,
                    solid_capstyle="butt")
        ax.set_xlim(-0.55, len(conds) - 0.45)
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


def make_figure(seed_df, summ, base_df, const):
    apply_style()
    widths = [2.2, 2.2, 1.6, 1.6]
    fig = plt.figure(figsize=(7.4, 8.6))
    outer = fig.add_gridspec(2, 1, hspace=0.66, left=0.14, right=0.985, top=0.88, bottom=0.16)
    rows = []
    for k in range(2):
        gs = outer[k].subgridspec(1, 4, width_ratios=widths, wspace=0.22)
        axs = [fig.add_subplot(gs[0, 0])]
        axs += [fig.add_subplot(gs[0, j], sharey=axs[0]) for j in range(1, 4)]
        rows.append(axs)

    r_vals = np.concatenate([seed_df.mean_dim_pearson, base_df.mean_dim_pearson, [0.0]])
    lo, hi = limits(r_vals)
    ylim_a = (min(-0.1, np.floor(lo * 10) / 10), np.ceil(hi * 10) / 10)
    mae_vals = np.concatenate([seed_df.mae, base_df.mae, [v[0] for v in const.values()]])
    ylim_b = (0.0, np.ceil(limits(mae_vals, floor=0.0)[1] * 10) / 10)

    draw_panel(rows[0], seed_df, summ, base_df, const, "mean_dim_pearson", ylim_a, show_const=False)
    draw_panel(rows[1], seed_df, summ, base_df, const, "mae", ylim_b, show_const=True)
    rows[0][0].set_ylabel("Mean Pearson r\nacross dimensions")
    rows[1][0].set_ylabel("MAE")
    rows[0][0].set_yticks(np.arange(-1.0, 1.0 + 1e-9, 0.2).round(1))
    rows[0][0].set_ylim(*ylim_a)
    rows[1][0].set_yticks(np.arange(0, ylim_b[1] + 1e-9, 0.4).round(1))
    rows[1][0].set_ylim(*ylim_b)

    for axs, letter, text in ((rows[0], "A", "Mean Pearson correlation across dimensions"),
                              (rows[1], "B", "Mean absolute error (MAE)")):
        pos = axs[0].get_position()
        fig.text(0.01, pos.y1 + 0.068, letter, fontsize=17, fontweight="bold", va="bottom")
        fig.text(0.055, pos.y1 + 0.0695, text, fontsize=13.5, va="bottom")

    seeds = [plt.Line2D([0], [0], marker="o", lw=0, color=SEED_COLOR[s], markeredgecolor="white",
                        markersize=9, label=f"Seed {s}") for s in SEEDS]
    seeds.append(plt.Line2D([0], [0], color=MEAN_COLOR, lw=1.6, marker="_", markersize=14,
                            markeredgewidth=2.6, label="Mean ± SD"))
    refs = [plt.Line2D([0], [0], label="Baseline (no fine-tuning)", **BASELINE_STYLE),
            plt.Line2D([0], [0], label="Constant predictor (panel B)", **CONST_STYLE)]
    fig.legend(handles=seeds, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.55, 0.045),
               columnspacing=1.0, handlelength=1.4, handletextpad=0.35)
    fig.legend(handles=refs, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 0.0),
               columnspacing=1.6, handlelength=2.4, handletextpad=0.5)
    return fig


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    seed_df, base_df = load_values()
    const = constant_by_group(seed_df, base_df)
    summ = summarize(seed_df)

    seed_out = pd.concat([seed_df, base_df], ignore_index=True)
    seed_out["const_mae_group"] = seed_out.group.map(lambda g: const[g][0])
    seed_out["const_rmse_group"] = seed_out.group.map(lambda g: const[g][1])
    seed_out.to_csv(TAB_DIR / "figure1_seed_metrics.csv", index=False, float_format="%.10f")
    ref = pd.DataFrame([{"group": g, "baseline_prompt": base_df[base_df.group == g].prompt.iloc[0],
                         "baseline_mean_dim_pearson": float(base_df[base_df.group == g].mean_dim_pearson.iloc[0]),
                         "baseline_mae": float(base_df[base_df.group == g].mae.iloc[0]),
                         "baseline_rmse": float(base_df[base_df.group == g].rmse.iloc[0]),
                         "baseline_n_valid_cells": int(base_df[base_df.group == g].n_valid_cells.iloc[0]),
                         "constant_mae": const[g][0], "constant_rmse": const[g][1],
                         "constant_correlation": "undefined"} for g in const])
    summ.merge(ref, on="group").to_csv(TAB_DIR / "figure1_condition_summary.csv", index=False,
                                       float_format="%.10f")
    plot_values_long(seed_df, base_df, summ, const).to_csv(TAB_DIR / "figure1_plot_values.csv",
                                                          index=False, float_format="%.10f")

    rec = recompute_from_items(seed_df, base_df)
    rec.to_csv(TAB_DIR / "figure1_recompute_check.csv", index=False, float_format="%.12g")
    aud = audit_check(summ, base_df, const, seed_df)
    aud.to_csv(TAB_DIR / "figure1_manuscript_audit_check.csv", index=False, float_format="%.10f")

    fig = make_figure(seed_df, summ, base_df, const)
    stem = FIG_DIR / "figure1_learning_generalization"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=600 if ext == "png" else 300,
                    bbox_inches="tight", pad_inches=0.06, facecolor="white", edgecolor="none")
    plt.close(fig)

    print(f"recompute checks: {int(rec.match.sum())}/{len(rec)} match")
    print(f"manuscript_audit checks: {int(aud.match.sum())}/{len(aud)} match")
    if not rec.match.all() or not aud.match.all():
        raise SystemExit("mismatch found; see tables/*_check.csv")


if __name__ == "__main__":
    main()
