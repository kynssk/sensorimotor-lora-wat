"""Phase 2A figures (English labels; PDF + SVG + PNG). Style follows scripts/symposium_style.py (Arial, Okabe-Ito).

  python phase2a/scripts/make_figures.py [--seed-id s1]
Reads phase2a/analysis/<seed>/...; writes phase2a/figures/<seed>/...
Main figures compare the four 4-dimension conditions; *_all variants add the two 11-dimension conditions.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from p2a_common import CONDITIONS, P2A, SM4, SM11

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 12, "legend.fontsize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0, "lines.markersize": 6,
    "pdf.fonttype": 42, "svg.fonttype": "none", "figure.facecolor": "white", "savefig.facecolor": "white",
    "legend.frameon": False, "svg.hashsalt": "phase2a"})

COLOR = {"baseline": "#8C8C8C", "sm_reduced": "#D55E00", "shuffled_reduced": "#CC79A7", "control_a": "#0072B2",
         "control_b": "#009E73", "sm_full": "#D55E00", "shuffled_full": "#CC79A7"}
LS = {c: "--" if c.endswith("_full") else "-" for c in COLOR}
MK = {"sm_reduced": "o", "shuffled_reduced": "s", "control_a": "^", "control_b": "D", "sm_full": "o",
      "shuffled_full": "s", "baseline": "o"}
LABEL = {"baseline": "Baseline", "sm_full": "SM full (11)", "shuffled_full": "Shuffled full (11)",
         "sm_reduced": "SM reduced (4)", "shuffled_reduced": "Shuffled reduced (4)",
         "control_a": "Control A (lexical knowledge)", "control_b": "Control B (form/statistics)"}
FOUR = ["sm_reduced", "shuffled_reduced", "control_a", "control_b"]
OWN = {"sm_full": "sm11", "shuffled_full": "sm11", "sm_reduced": "sm4", "shuffled_reduced": "sm4",
       "control_a": "ctrl_a", "control_b": "ctrl_b"}
WCOL = {"Joy": "#E69F00", "Surprise": "#009E73", "Sadness": "#0072B2"}
WMK = {"Joy": "o", "Surprise": "s", "Sadness": "^"}


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def mfill(c):
    return "white" if c.endswith("_full") else COLOR[c]


def with_baseline(df, conds, key_cols):
    """Prepend the shared baseline (iteration 0) to each condition's curve."""
    b = df[df.model == "baseline"]
    parts = [df[df.model.isin(conds)]]
    for c in conds:
        bb = b.copy()
        bb["model"] = c
        parts.append(bb)
    return pd.concat(parts).sort_values(key_cols)


def fig_losses(A, F, conds, tag):
    L = pd.read_csv(A / "training/losses.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for c in conds:
        tr = L[(L.condition == c) & (L.kind == "train")]
        va = L[(L.condition == c) & (L.kind == "val")]
        axes[0].plot(tr.iteration, tr.train_loss.rolling(5, min_periods=1).mean(), color=COLOR[c], ls=LS[c],
                     label=LABEL[c], lw=1.5)
        axes[1].plot(va.iteration, va.val_loss, color=COLOR[c], ls=LS[c], marker=MK[c], mfc=mfill(c), label=LABEL[c])
    for ax, t in zip(axes, ("Training loss (10-it windows, 5-window mean)", "Validation loss (Valid 200 words)")):
        ax.set_xlabel("Iteration (batch size 4; 500 it = 1 epoch)")
        ax.set_ylabel("Cross-entropy (answer tokens)")
        ax.set_title(t)
        ax.set_yscale("log")
        for e in (500, 1000):
            ax.axvline(e, color="0.85", lw=1, zorder=0)
    axes[1].legend(loc="upper right")
    save(fig, F / f"training/loss_curves_{tag}")


def fig_own_task(A, F):
    S = pd.read_csv(A / "rating/metrics_summary.csv")
    for items in ("valid", "test"):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
        for ax, c in zip(axes.ravel(), CONDITIONS):
            d = S[(S.prompt == OWN[c]) & (S["items"] == items) & (S.target == "true") & (S.subset == "own") &
                  S.model.isin(["baseline", c])].sort_values("iteration")
            ax.plot(d.iteration, d.mae, color=COLOR[c], marker="o", label="MAE")
            ax.plot(d.iteration, d.rmse, color=COLOR[c], marker="s", ls=":", label="RMSE")
            ax.plot(d.iteration, d.const_mae, color="black", ls="--", lw=1, label="Train-mean MAE")
            ax.plot(d.iteration, d.const_rmse, color="black", ls=":", lw=1, label="Train-mean RMSE")
            ax.set_title(LABEL[c] + ("\n(scored vs true ratings)" if c.startswith("shuffled") else ""))
            ax.set_ylim(bottom=0)
        for ax in axes[1]:
            ax.set_xlabel("Iteration")
        for ax in axes[:, 0]:
            ax.set_ylabel("Error (0–5 scale)")
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"Own-task rating error on unseen {items.capitalize()} words (it 0 = shared baseline)")
        fig.tight_layout()
        save(fig, F / f"rating/own_task_error_{items}")
        # mean per-dimension correlation
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, m in zip(axes, ("mean_dim_pearson", "mean_centered_profile_r")):
            for c in CONDITIONS:
                d = S[(S.prompt == OWN[c]) & (S["items"] == items) & (S.target == "true") & (S.subset == "own") &
                      S.model.isin(["baseline", c])].sort_values("iteration")
                ax.plot(d.iteration, d[m], color=COLOR[c], ls=LS[c], marker=MK[c], mfc=mfill(c), label=LABEL[c])
            ax.axhline(0, color="0.7", lw=1)
            ax.set_xlabel("Iteration")
            ax.set_ylabel({"mean_dim_pearson": "Mean per-dimension Pearson r",
                           "mean_centered_profile_r": "Mean centred profile r"}[m])
        axes[0].legend(fontsize=8)
        fig.suptitle(f"Own-task generalisation ({items.capitalize()}); shuffled scored vs true ratings")
        fig.tight_layout()
        save(fig, F / f"rating/own_task_correlation_{items}")


def fig_per_dim(A, F):
    P = pd.read_csv(A / "rating/metrics_per_dim.csv")
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True, sharey=True)
    cmap = plt.get_cmap("tab20")
    for ax, c in zip(axes.ravel(), CONDITIONS):
        d = P[(P.prompt == OWN[c]) & (P["items"] == "valid") & (P.target == "true") & P.model.isin(["baseline", c])]
        for k, (dim, g) in enumerate(d.groupby("dim", sort=False)):
            g = g.sort_values("iteration")
            ax.plot(g.iteration, g.pearson, marker=".", color=cmap(k % 20), label=dim, lw=1.4)
        ax.set_title(LABEL[c])
        ax.axhline(0, color="0.7", lw=1)
        ax.legend(fontsize=7, ncol=2)
    for ax in axes[1]:
        ax.set_xlabel("Iteration")
    for ax in axes[:, 0]:
        ax.set_ylabel("Pearson r (Valid)")
    fig.suptitle("Per-dimension correlation with targets on Valid words")
    fig.tight_layout()
    save(fig, F / "rating/per_dimension_correlation_valid")


def fig_transfer(A, F):
    S = pd.read_csv(A / "rating/metrics_summary.csv")
    d0 = S[(S.prompt == "sm11") & (S["items"] == "test") & (S.target == "true")]
    for tag, conds in (("4dim", FOUR), ("all", CONDITIONS)):
        fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
        for j, sub in enumerate(("sel4", "unsel7", "own")):
            for c in conds:
                d = d0[(d0.subset == sub) & d0.model.isin(["baseline", c])].sort_values("iteration")
                axes[0, j].plot(d.iteration, d.mean_dim_pearson, color=COLOR[c], ls=LS[c], marker=MK[c],
                                mfc=mfill(c), label=LABEL[c])
                axes[1, j].plot(d.iteration, d.mae, color=COLOR[c], ls=LS[c], marker=MK[c], mfc=mfill(c))
            dc = d0[(d0.subset == sub) & (d0.model == "baseline")]
            axes[1, j].axhline(float(dc.const_mae.iloc[0]), color="black", ls="--", lw=1, label="Train-mean MAE")
            title = {"sel4": "Selected 4 (Gus, Vis, Head, Torso)", "unsel7": "Unselected 7", "own": "All 11"}[sub]
            axes[0, j].set_title(title)
            axes[1, j].set_xlabel("Iteration")
        axes[0, 0].set_ylabel("Mean per-dimension Pearson r")
        axes[1, 0].set_ylabel("MAE (0–5)")
        axes[0, 0].legend(fontsize=8)
        axes[1, 0].legend(fontsize=8)
        fig.suptitle("Cross-task transfer: common 11-d sensorimotor prompt on Test words")
        fig.tight_layout()
        save(fig, F / f"rating/transfer_sm11_test_{tag}")


def fig_recall(A, F):
    S = pd.read_csv(A / "rating/metrics_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, conds in ((axes[0], "sm11", ["sm_full", "shuffled_full"]), (axes[1], "sm4", ["sm_reduced", "shuffled_reduced"])):
        for c in conds:
            for tgt, ls in (("true", "-"), ("assigned", ":")):
                d = S[(S.prompt == key) & (S["items"] == "recall") & (S.target == tgt) & (S.subset == "own") &
                      S.model.isin(["baseline", c])].sort_values("iteration")
                ax.plot(d.iteration, d.mean_dim_pearson, color=COLOR[c], ls=ls, marker=MK[c],
                        label=f"{LABEL[c]} vs {tgt}")
        ax.axhline(0, color="0.7", lw=1)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Mean per-dimension Pearson r")
        ax.set_title(f"Train-word recall probe ({'11' if key == 'sm11' else '4'} dims, 200 words)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, F / "rating/recall_true_vs_assigned")


def fig_wat(A, F):
    T = pd.read_csv(A / "wat/trials.csv")
    M = pd.read_csv(A / "wat/metrics.csv")
    V = pd.read_csv(A / "wat/validity.csv")
    its = sorted(set(T.iteration) - {0})
    for tag, conds in (("4dim", FOUR), ("all", CONDITIONS)):
        fig, axes = plt.subplots(len(conds), len(its) + 1, figsize=(2.6 * (len(its) + 1), 2.6 * len(conds)),
                                 sharex=True, sharey=True)
        for i, c in enumerate(conds):
            for j, it in enumerate([0] + its):
                ax = axes[i, j]
                d = T[(T.model == ("baseline" if it == 0 else c)) & (T.iteration == it) & T.valid_relaxed]
                for w in ("Joy", "Surprise", "Sadness"):
                    ax.scatter(d[f"{w}_x"], d[f"{w}_y"], s=12, alpha=0.45, color=WCOL[w], marker=WMK[w],
                               edgecolor="none", label=w)
                ax.axhline(0, color="0.85", lw=0.8, zorder=0)
                ax.axvline(0, color="0.85", lw=0.8, zorder=0)
                ax.set_xlim(-10.5, 10.5)
                ax.set_ylim(-10.5, 10.5)
                ax.set_aspect("equal")
                if i == 0:
                    ax.set_title("Baseline (it 0)" if it == 0 else f"it {it}", fontsize=10)
                if j == 0:
                    ax.set_ylabel(LABEL[c].replace(" (", "\n("), fontsize=9)
                ax.text(9.5, -9.5, f"n={len(d)}", ha="right", fontsize=8)
        axes[0, 0].legend(fontsize=7, loc="upper left", markerscale=1.5)
        fig.suptitle("WAT coordinates (relaxed-valid trials; no jitter; overlapping points are darker)")
        fig.tight_layout()
        save(fig, F / f"wat/xy_scatter_{tag}")

    m = M[(M.criterion == "relaxed") & (M.dataset == "all_valid")]
    mm = with_baseline(m, CONDITIONS, ["model", "iteration"])
    specs = [("JoySad_y", "Joy − Sadness (y)"), ("JoySur_y", "Joy − Surprise (y)"), ("SurSad_y", "Surprise − Sadness (y)"),
             ("between_y", "Surprise strictly between Joy and Sadness (y), proportion"), ("JoySad_x", "Joy − Sadness (x)")]
    for key, lab in specs:
        for tag, conds in (("4dim", FOUR), ("all", CONDITIONS)):
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            for k, c in enumerate(conds):
                d = mm[mm.model == c].sort_values("iteration")
                off = (k - (len(conds) - 1) / 2) * 12
                ax.errorbar(d.iteration + off, d[f"{key}_mean"],
                            yerr=[d[f"{key}_mean"] - d[f"{key}_ci_low"], d[f"{key}_ci_high"] - d[f"{key}_mean"]],
                            color=COLOR[c], ls=LS[c], marker=MK[c], mfc=mfill(c), capsize=3, label=LABEL[c])
            ax.set_xlabel("Iteration (small horizontal dodge between conditions)")
            ax.set_ylabel(lab if len(lab) < 30 else "Proportion of valid trials")
            ax.set_title(lab + "\nrelaxed criterion, all valid trials, 95% CI over trials")
            ax.legend(fontsize=8)
            save(fig, F / f"wat/curve_{key}_{tag}")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    vv = with_baseline(V, CONDITIONS, ["model", "iteration"])
    for ax, crit in zip(axes, ("relaxed", "normal", "strict")):
        for c in CONDITIONS:
            d = vv[(vv.model == c) & (vv.criterion == crit)].sort_values("iteration")
            ax.plot(d.iteration, d.valid_rate, color=COLOR[c], ls=LS[c], marker=MK[c], mfc=mfill(c), label=LABEL[c])
        ax.set_title(f"{crit.capitalize()} criterion" + (" (primary)" if crit == "relaxed" else ""))
        ax.set_xlabel("Iteration")
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("WAT valid-response rate (120 trials)")
    axes[0].legend(fontsize=8)
    save(fig, F / "wat/validity_curves")


def fig_if(A, F):
    S = pd.read_csv(A / "if/summary.csv")
    S = with_baseline(S, CONDITIONS, ["model", "iteration"])
    types = ["all", "coord_copy", "coord_describe", "range_number", "multi_item"]
    fig, axes = plt.subplots(2, 5, figsize=(18, 7), sharex=True, sharey=True)
    for i, metric in enumerate(("relaxed_correct", "strict_correct")):
        for ax, t in zip(axes[i], types):
            for c in CONDITIONS:
                d = S[(S.model == c) & (S.type == t)].sort_values("iteration")
                ax.plot(d.iteration, d[metric], color=COLOR[c], ls=LS[c], marker=MK[c], mfc=mfill(c), label=LABEL[c])
            ax.set_title(f"{t} ({metric.split('_')[0]})", fontsize=10)
            ax.set_ylim(-0.02, 1.02)
            if i == 1:
                ax.set_xlabel("Iteration")
    axes[0, 0].set_ylabel("Proportion correct")
    axes[1, 0].set_ylabel("Proportion correct")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Instruction-following control task (80 items; T = 1.0 as in WAT)")
    fig.tight_layout()
    save(fig, F / "if/if_accuracy_curves")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-id", default="s1")
    a = ap.parse_args()
    A = P2A / f"analysis/{a.seed_id}"
    F = P2A / f"figures/{a.seed_id}"
    fig_losses(A, F, FOUR, "4dim")
    fig_losses(A, F, CONDITIONS, "all")
    fig_own_task(A, F)
    fig_per_dim(A, F)
    fig_transfer(A, F)
    fig_recall(A, F)
    fig_wat(A, F)
    fig_if(A, F)
    print("figures ->", F)


if __name__ == "__main__":
    main()
