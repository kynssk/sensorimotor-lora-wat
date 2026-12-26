"""Manuscript Figure 5: Changes in spatial-emotion mapping across fine-tuning.

Plots Joy - Sadness y-coordinate difference (relaxed WAT criterion) across
evaluated training checkpoints (iterations 200, 500, 1000, 1500) for all 6
training conditions, organized in the same condition order and grouping as
Manuscript Figures 1-4.

Main figure: confirmatory seeds s2-s5 (individual trajectories + mean line +
mean ± SD shaded band) and shared Baseline (iteration 0) as a horizontal
reference line.
Supplementary figure: adds exploratory seed s1 (open markers, dashed line);
mean and SD band remain s2-s5.

No new statistical tests are performed (checkpoints are not independent).
Reads saved tables only (wat_learning_curves.csv; WAT trials.csv and
manuscript_audit/results_audit.csv for verification). No training or inference.
Writes only under manuscript_figures/figure5_learning_curves/.
"""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_figure5")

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
SRC = P2B / "analysis" / "experimental" / "wat_learning_curves.csv"
TRIALS = {s: P2B / "analysis" / s / "wat" / "trials.csv" for s in ("s2", "s3", "s4", "s5")}
TRIALS["s1"] = ROOT / "phase2a" / "analysis" / "s1" / "wat" / "trials.csv"
FIG_DIR = HERE / "figures"
TAB_DIR = HERE / "tables"

SEEDS = ["s2", "s3", "s4", "s5"]
ALL_SEEDS = ["s1"] + SEEDS
ITERATIONS = [200, 500, 1000, 1500]
CRITERION = "relaxed"

SEED_COLOR = {"s2": "#0072B2", "s3": "#D55E00", "s4": "#009E73", "s5": "#CC79A7"}
MEAN_COLOR = "#222222"
BASELINE_STYLE = {"color": "#333333", "ls": (0, (1.2, 1.6)), "lw": 2.0}

# Same condition order and grouping as Figures 1-4, arranged in 3 rows x 2 columns.
ROW_GROUPS = [
    ("Sensorimotor (4 dimensions)", ["sm_reduced", "shuffled_reduced"]),
    ("Sensorimotor (11 dimensions)", ["sm_full", "shuffled_full"]),
    ("Control conditions (4 dimensions)", ["control_a", "control_b"]),
]
CONDITIONS = [c for _, conds in ROW_GROUPS for c in conds]
LABEL = {
    "sm_reduced": "SM reduced",
    "shuffled_reduced": "Shuffled reduced",
    "sm_full": "SM full",
    "shuffled_full": "Shuffled full",
    "control_a": "Control A",
    "control_b": "Control B",
}


def apply_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.labelsize": 12.5,
        "axes.titlesize": 12,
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


def load_values():
    df = pd.read_csv(SRC)
    df = df[df.criterion == CRITERION].copy()

    rows = []
    for seed in ALL_SEEDS:
        for cond in CONDITIONS:
            for it in ITERATIONS:
                r = one_row(df, seed=seed, model=cond, iteration=it)
                rows.append({
                    "seed": seed,
                    "condition": cond,
                    "iteration": int(it),
                    "criterion": CRITERION,
                    "n_valid": int(r.n_valid),
                    "JoySad_y": float(r.JoySad_y),
                    "Joy_y": float(r.Joy_y),
                    "Sadness_y": float(r.Sadness_y),
                })
    seed_df = pd.DataFrame(rows)

    base = df[(df.model == "baseline") & (df.iteration == 0)]
    if sorted(base.seed) != sorted(ALL_SEEDS):
        raise SystemExit(f"baseline rows for seeds {sorted(base.seed)}")
    for c in ("n_valid", "JoySad_y", "Joy_y", "Sadness_y"):
        if base[c].nunique() != 1:
            raise SystemExit(f"baseline {c} differs between duplicated seed rows")
    b = base.iloc[0]
    base_df = pd.DataFrame([{
        "seed": "shared",
        "condition": "baseline",
        "iteration": 0,
        "criterion": CRITERION,
        "n_valid": int(b.n_valid),
        "JoySad_y": float(b.JoySad_y),
        "Joy_y": float(b.Joy_y),
        "Sadness_y": float(b.Sadness_y),
    }])
    return seed_df, base_df


def summarize(seed_df, seeds):
    rows = []
    for cond in CONDITIONS:
        for it in ITERATIONS:
            part = seed_df[(seed_df.condition == cond) & (seed_df.iteration == it) & seed_df.seed.isin(seeds)]
            if sorted(part.seed) != sorted(seeds):
                raise SystemExit(f"{cond} it{it}: seeds {sorted(part.seed)}")
            v = part["JoySad_y"].to_numpy(float)
            rows.append({
                "condition": cond,
                "iteration": int(it),
                "n_seeds": len(part),
                "JoySad_y_mean": float(v.mean()),
                "JoySad_y_sd": float(v.std(ddof=1)),
                "JoySad_y_min": float(v.min()),
                "JoySad_y_max": float(v.max()),
            })
    return pd.DataFrame(rows)


def recompute_checks(seed_df, base_df):
    rows = []
    for seed in ALL_SEEDS:
        trials = pd.read_csv(TRIALS[seed])
        for cond in CONDITIONS:
            for it in ITERATIONS:
                t = one_row(seed_df, seed=seed, condition=cond, iteration=it)
                v = trials[(trials.model == cond) & (trials.iteration == it)]
                v = v[v.valid_relaxed.astype(bool)]
                rec_n = len(v)
                rec_val = float((v["Joy_y"].astype(float) - v["Sadness_y"].astype(float)).mean())
                for qty, tv, rv in (("n_valid", float(t.n_valid), float(rec_n)),
                                    ("JoySad_y", float(t.JoySad_y), rec_val)):
                    rows.append({
                        "seed": seed, "condition": cond, "iteration": it,
                        "quantity": qty, "table_value": tv, "recomputed_value": rv,
                        "abs_diff": abs(tv - rv), "match": abs(tv - rv) <= 1e-12,
                    })
        # Baseline from each seed's trials.csv
        vb = trials[(trials.model == "baseline") & (trials.iteration == 0)]
        vb = vb[vb.valid_relaxed.astype(bool)]
        b = base_df.iloc[0]
        for qty, tv, rv in (("n_valid", float(b.n_valid), float(len(vb))),
                            ("JoySad_y", float(b.JoySad_y),
                             float((vb["Joy_y"].astype(float) - vb["Sadness_y"].astype(float)).mean()))):
            rows.append({
                "seed": f"shared (from {seed} trials.csv)", "condition": "baseline", "iteration": 0,
                "quantity": qty, "table_value": tv, "recomputed_value": rv,
                "abs_diff": abs(tv - rv), "match": abs(tv - rv) <= 1e-12,
            })
    return pd.DataFrame(rows)


def audit_checks(seed_df):
    """Verify directional counts across checkpoints against manuscript_audit/results_audit.csv (R36-R43)."""
    ra = pd.read_csv(AUDIT / "results_audit.csv", dtype=str).set_index("id")
    s = seed_df[seed_df.seed.isin(SEEDS)].pivot(
        index=["iteration", "seed"], columns="condition", values="JoySad_y"
    )
    checks = [
        ("R36", "sm_full", "shuffled_full", 200, 4),
        ("R36-500", "sm_full", "shuffled_full", 500, 4),
        ("R36-1000", "sm_full", "shuffled_full", 1000, 4),
        ("R36-1500", "sm_full", "shuffled_full", 1500, 4),
        ("R37", "sm_reduced", "shuffled_reduced", 200, 3),
        ("R38", "sm_reduced", "shuffled_reduced", 500, 4),
        ("R39", "sm_reduced", "control_a", 200, 2),
        ("R40", "sm_reduced", "control_a", 500, 2),
        ("R41", "sm_reduced", "control_a", 1000, 3),
        ("R42", "sm_reduced", "control_a", 1500, 4),
        ("R43-200", "control_b", "sm_reduced", 200, 4),
        ("R43", "control_b", "sm_reduced", 500, 3),
        ("R43-1000", "control_b", "sm_reduced", 1000, 4),
        ("R43-1500", "control_b", "sm_reduced", 1500, 4),
    ]
    rows = []
    for rid, a, b, it, expected in checks:
        diffs = (s.loc[it, a] - s.loc[it, b]).reindex(SEEDS)
        n_pos = int((diffs > 0).sum())
        ms_val = ra.loc[rid, "manuscript_value"] if rid in ra.index else ""
        rows.append({
            "audit_source": f"results_audit.csv {rid}",
            "item": f"{a} > {b} at it{it} (s2-s5)",
            "figure_value": f"{n_pos}/4",
            "reference_value": f"{expected}/4 (audit ms={ms_val})",
            "match": n_pos == expected,
            "note": "; ".join(f"{sd}:{v:.3f}" for sd, v in diffs.items()),
        })
    return pd.DataFrame(rows)


def plot_values_long(seed_df, base_df, summ, seeds, figure_id):
    rows = []
    for _, r in seed_df[seed_df.seed.isin(seeds)].iterrows():
        rows.append({
            "figure": figure_id, "condition": r.condition, "iteration": int(r.iteration),
            "element": "seed", "seed": r.seed, "value": r.JoySad_y,
            "n_valid": int(r.n_valid), "source": str(SRC.relative_to(ROOT)),
        })
    for _, r in summ.iterrows():
        for stat in ("mean", "sd"):
            rows.append({
                "figure": figure_id, "condition": r.condition, "iteration": int(r.iteration),
                "element": f"seed_{stat}", "seed": "s2-s5", "value": r[f"JoySad_y_{stat}"],
                "n_valid": np.nan, "source": "computed from s2-s5 seed values (SD: ddof=1)",
            })
    b = base_df.iloc[0]
    rows.append({
        "figure": figure_id, "condition": "baseline", "iteration": 0,
        "element": "baseline_reference", "seed": "shared", "value": b.JoySad_y,
        "n_valid": int(b.n_valid), "source": str(SRC.relative_to(ROOT)),
    })
    out = pd.DataFrame(rows)
    out["n_valid"] = out["n_valid"].astype("Int64")
    return out


def make_figure(seed_df, summ, base_df, seeds):
    apply_style()
    s1 = "s1" in seeds
    base_y = float(base_df.iloc[0].JoySad_y)

    W = 7.4
    row_h = 1.95
    top_pad = 0.55
    row_gap = 0.72
    bot_pad = 1.45
    H = top_pad + 3 * row_h + 2 * row_gap + bot_pad

    left, right, col_gap = 0.11, 0.98, 0.055
    col_w = (right - left - col_gap) / 2.0

    fig = plt.figure(figsize=(W, H))
    ylim = (2.5, 11.2)

    for r_idx, (group_title, conds) in enumerate(ROW_GROUPS):
        top_in = top_pad + r_idx * (row_h + row_gap)
        y0 = 1.0 - (top_in + row_h) / H
        y1 = 1.0 - top_in / H
        # Group header centered above the row pair
        fig.text(left + (right - left) / 2.0, y1 + 0.30 / H, group_title,
                 ha="center", va="bottom", fontsize=12.5, fontweight="bold")

        for c_idx, cond in enumerate(conds):
            x0 = left + c_idx * (col_w + col_gap)
            ax = fig.add_axes([x0, y0, col_w, y1 - y0])

            # Baseline reference line
            ax.axhline(base_y, zorder=1, **BASELINE_STYLE)

            # Mean ± SD band (s2-s5)
            s_cond = summ[summ.condition == cond].sort_values("iteration")
            xs = s_cond.iteration.to_numpy(float)
            ms = s_cond.JoySad_y_mean.to_numpy(float)
            sds = s_cond.JoySad_y_sd.to_numpy(float)
            ax.fill_between(xs, ms - sds, ms + sds, color=MEAN_COLOR, alpha=0.14,
                            linewidth=0, zorder=2)

            # Individual seed trajectories
            for sd in seeds:
                p = seed_df[(seed_df.condition == cond) & (seed_df.seed == sd)].sort_values("iteration")
                if sd == "s1":
                    ax.plot(p.iteration, p.JoySad_y, color="#000000", ls="--", lw=1.2,
                            marker="o", markersize=5.8, markerfacecolor="white",
                            markeredgecolor="#000000", markeredgewidth=1.1, zorder=4)
                else:
                    ax.plot(p.iteration, p.JoySad_y, color=SEED_COLOR[sd], ls="-", lw=1.5,
                            marker="o", markersize=5.5, markeredgecolor="white",
                            markeredgewidth=0.6, alpha=0.9, zorder=3)

            # Mean trajectory (s2-s5)
            ax.plot(xs, ms, color=MEAN_COLOR, lw=2.5, zorder=5)

            ax.set_title(LABEL[cond], pad=6, fontsize=11.5)
            ax.set_xlim(110, 1590)
            ax.set_xticks(ITERATIONS)
            ax.set_xticklabels([str(i) for i in ITERATIONS] if r_idx == 2 else [])
            ax.set_ylim(*ylim)
            ax.set_yticks([4, 6, 8, 10])
            ax.grid(axis="y", color="#E6E6E6", lw=0.7, zorder=0)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

            if c_idx == 0:
                ax.set_ylabel("Joy − Sadness\n(y difference)")
            else:
                ax.tick_params(axis="y", labelleft=False)

            if r_idx == 2:
                ax.set_xlabel("Training iterations")

    # Legend at bottom
    seed_h = []
    if s1:
        seed_h.append(plt.Line2D([0], [0], color="#000000", ls="--", lw=1.2, marker="o",
                                 markersize=6.5, markerfacecolor="white",
                                 markeredgecolor="#000000", markeredgewidth=1.1,
                                 label="Seed s1 (exploratory)"))
    for sd in SEEDS:
        seed_h.append(plt.Line2D([0], [0], color=SEED_COLOR[sd], ls="-", lw=1.5, marker="o",
                                 markersize=6.5, markeredgecolor="white",
                                 label=f"Seed {sd}"))
    mean_h = plt.Line2D([0], [0], color=MEAN_COLOR, lw=2.5,
                        label="Mean (s2–s5)" if s1 else "Mean")
    sd_h = plt.Rectangle((0, 0), 1, 1, facecolor=MEAN_COLOR, alpha=0.18, edgecolor="none",
                         label="±1 SD (s2–s5)" if s1 else "±1 SD")
    base_h = plt.Line2D([0], [0], label="Baseline (no fine-tuning)", **BASELINE_STYLE)

    step = 0.32 / H
    if s1:
        rows_leg = [(seed_h, 1.8), ([mean_h, sd_h, base_h], 2.0)]
    else:
        rows_leg = [(seed_h, 1.6), ([mean_h, sd_h, base_h], 2.0)]
    for k, (handles, hl) in enumerate(rows_leg[::-1]):
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
                   bbox_to_anchor=(0.54, (0.10 + k * 0.32) / H),
                   columnspacing=1.1, handlelength=hl, handletextpad=0.45)
    return fig


def save_figure(fig, stem):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=600 if ext == "png" else 300,
                    bbox_inches="tight", pad_inches=0.06, facecolor="white", edgecolor="none")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    seed_df, base_df = load_values()
    summ = summarize(seed_df, SEEDS)
    summ_s1s5 = summarize(seed_df, ALL_SEEDS)

    rec = recompute_checks(seed_df, base_df)
    aud = audit_checks(seed_df)

    seed_df.to_csv(TAB_DIR / "figure5_seed_values.csv", index=False, float_format="%.10f")
    base_df.to_csv(TAB_DIR / "figure5_baseline.csv", index=False, float_format="%.10f")
    summ.to_csv(TAB_DIR / "figure5_condition_summary.csv", index=False, float_format="%.10f")
    summ_s1s5.to_csv(TAB_DIR / "figure5_condition_summary_s1_s5_not_plotted.csv",
                     index=False, float_format="%.10f")
    plot_values_long(seed_df, base_df, summ, SEEDS, "main").to_csv(
        TAB_DIR / "figure5_plot_values.csv", index=False, float_format="%.10f")
    plot_values_long(seed_df, base_df, summ, ALL_SEEDS, "supplement_s1").to_csv(
        TAB_DIR / "figure5_plot_values_with_s1.csv", index=False, float_format="%.10f")
    rec.to_csv(TAB_DIR / "figure5_recompute_check.csv", index=False, float_format="%.12f")
    aud.to_csv(TAB_DIR / "figure5_manuscript_audit_check.csv", index=False)

    save_figure(make_figure(seed_df, summ, base_df, SEEDS),
                FIG_DIR / "figure5_learning_curves")
    save_figure(make_figure(seed_df, summ, base_df, ALL_SEEDS),
                FIG_DIR / "figure5_learning_curves_with_s1")

    print(f"recompute checks: {int(rec.match.sum())}/{len(rec)} match")
    print(f"manuscript_audit checks: {int(aud.match.sum())}/{len(aud)} match")
    print("baseline JoySad_y:", float(base_df.iloc[0].JoySad_y))
    if not (rec.match.all() and aud.match.all()):
        raise SystemExit("mismatch found; see tables/")


if __name__ == "__main__":
    main()
