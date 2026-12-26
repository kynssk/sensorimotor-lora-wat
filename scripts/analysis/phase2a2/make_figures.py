"""Phase 2A.2 figures (English; PDF+SVG+PNG)."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from p2a2_common import (COLOR, CONDITIONS, FOUR, LABEL, LS, MK, P2A2, WORDS, WCOL, mfill)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 12, "legend.fontsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0, "lines.markersize": 6,
    "pdf.fonttype": 42, "svg.fonttype": "none", "figure.facecolor": "white", "savefig.facecolor": "white",
    "legend.frameon": False, "svg.hashsalt": "phase2a2"})


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def with_base(df, model_col="model"):
    """Duplicate baseline rows under each condition name for plotting curves from it0."""
    b = df[df[model_col] == "baseline"]
    parts = [df[df[model_col].isin(CONDITIONS)]]
    for c in CONDITIONS:
        bb = b.copy(); bb[model_col] = c
        parts.append(bb)
    return pd.concat(parts)


def plot_word_coords():
    W = pd.read_csv(P2A2 / "analysis/wat/word_coordinates.csv")
    W = W[(W.criterion == "relaxed") & (W.axis.isin(["x", "y"]))]
    for tag, conds in (("4dim", FOUR), ("all", CONDITIONS)):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
        for j, w in enumerate(WORDS):
            for i, ax_name in enumerate("xy"):
                ax = axes[i, j]
                for c in conds:
                    d = with_base(W[(W.word == w) & (W.axis == ax_name)])
                    d = d[d.model == c].sort_values("iteration")
                    ax.errorbar(d.iteration, d["mean"],
                                yerr=[d["mean"] - d.ci_low, d.ci_high - d["mean"]],
                                color=COLOR[c], ls=LS[c], marker=MK[c], mfc=mfill(c), capsize=2, label=LABEL[c])
                ax.axhline(0, color="0.85", lw=1)
                ax.set_title(f"{w} ({ax_name})")
                if i == 1:
                    ax.set_xlabel("Iteration")
                if j == 0:
                    ax.set_ylabel(f"Mean {ax_name} (±95% CI over trials)")
        axes[0, 0].legend(fontsize=7)
        fig.suptitle("WAT word coordinates (relaxed-valid trials)")
        fig.tight_layout()
        save(fig, P2A2 / f"figures/wat/word_coordinates_{tag}")


def plot_joysur_curves():
    P = pd.read_csv(P2A2 / "analysis/wat/pairwise_relations.csv")
    P = P[P.criterion == "relaxed"]
    for key, ylab, title in [
        ("JoySur_y_mean", "Joy − Surprise (y)", "Joy − Surprise y-difference"),
        ("SurSad_y_mean", "Surprise − Sadness (y)", "Surprise − Sadness y-difference"),
        ("euclid_JoySur_mean", "Euclidean distance", "Joy–Surprise Euclidean distance"),
        ("prop_Surprise_strictly_between_y", "Proportion", "Surprise strictly between Joy and Sadness (y)"),
    ]:
        for tag, conds in (("4dim", FOUR), ("all", CONDITIONS)):
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            for k, c in enumerate(conds):
                d = with_base(P); d = d[d.model == c].sort_values("iteration")
                off = (k - (len(conds) - 1) / 2) * 12
                ax.plot(d.iteration + off, d[key], color=COLOR[c], ls=LS[c], marker=MK[c], mfc=mfill(c),
                        label=LABEL[c])
            ax.set_xlabel("Iteration"); ax.set_ylabel(ylab); ax.set_title(title + "\nrelaxed, all valid trials")
            ax.legend(fontsize=8)
            save(fig, P2A2 / f"figures/wat/curve_{key}_{tag}")


def plot_relative():
    R = pd.read_csv(P2A2 / "analysis/wat/surprise_relative_position.csv")
    R = R[(R.criterion == "relaxed") & (R.threshold == 0.01)]
    for tag, conds in (("4dim", FOUR), ("all", CONDITIONS)):
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for c in conds:
            d = with_base(R); d = d[d.model == c].sort_values("iteration")
            ax.plot(d.iteration, d.R_y_trial_median, color=COLOR[c], ls=LS[c], marker=MK[c], mfc=mfill(c),
                    label=LABEL[c])
        ax.axhline(0.5, color="black", ls=":", lw=1, label="Midpoint (0.5)")
        ax.axhline(1.0, color="0.7", ls="--", lw=1)
        ax.axhline(0.0, color="0.7", ls="--", lw=1)
        ax.set_xlabel("Iteration"); ax.set_ylabel("Median trial R_y (Sadness=0, Joy=1)")
        ax.set_title("Surprise relative height R_y\n(|Joy_y−Sadness_y| ≥ 0.01; not clipped)")
        ax.legend(fontsize=8)
        save(fig, P2A2 / f"figures/wat/relative_Ry_median_{tag}")

    # distribution at it1500
    T = pd.read_csv(P2A2 / "analysis/wat/relative_position_trials.csv")
    T = T[(T.criterion == "relaxed") & (T.threshold == 0.01) & (T.iteration.isin([0, 1500]))]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
    for ax, c in zip(axes.ravel(), CONDITIONS):
        for it, alpha in ((0, 0.35), (1500, 0.7)):
            model = "baseline" if it == 0 else c
            d = T[(T.model == model) & (T.iteration == it)].R_y.dropna()
            ax.hist(d.clip(-1, 2), bins=20, alpha=alpha, color=COLOR[c], label=f"it {it}", density=True)
        ax.axvline(0.5, color="black", ls=":", lw=1)
        ax.set_title(LABEL[c]); ax.set_xlim(-1, 2)
    axes[1, 0].set_xlabel("R_y (clipped for display only)"); axes[0, 0].set_ylabel("Density")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Distribution of trial-level R_y (display clipped to [−1, 2]; stats use unclipped values)")
    fig.tight_layout()
    save(fig, P2A2 / "figures/wat/relative_Ry_distributions")


def plot_spatial():
    S = pd.read_csv(P2A2 / "analysis/wat/spatial_spread.csv")
    S = S[S.criterion == "relaxed"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    specs = [("JoySad_x_mean", "Joy − Sadness (x)"), ("JoySad_y_mean", "Joy − Sadness (y)"),
             ("mean_pairwise_euclid", "Mean pairwise Euclidean distance"),
             ("mean_dist_from_origin", "Mean distance from origin")]
    for ax, (key, lab) in zip(axes.ravel(), specs):
        for c in CONDITIONS:
            d = with_base(S); d = d[d.model == c].sort_values("iteration")
            ax.plot(d.iteration, d[key], color=COLOR[c], ls=LS[c], marker=MK[c], mfc=mfill(c), label=LABEL[c])
        ax.set_title(lab); ax.set_xlabel("Iteration")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Vertical vs horizontal / overall spatial extent (relaxed)")
    fig.tight_layout()
    save(fig, P2A2 / "figures/wat/spatial_spread")


def plot_robustness():
    R = pd.read_csv(P2A2 / "analysis/wat/robustness_comparisons.csv")
    R = R[(R.dataset == "all_valid") & (R.metric.isin(["JoySad_y", "JoySur_y"])) &
          (R.A + "_" + R.B).isin([f"{a}_{b}" for a, b in [
              ("sm_reduced", "shuffled_reduced"), ("sm_reduced", "control_a"),
              ("sm_reduced", "control_b"), ("sm_full", "shuffled_full")]])]
    pairs = [("sm_reduced", "shuffled_reduced"), ("sm_reduced", "control_a"),
             ("sm_reduced", "control_b"), ("sm_full", "shuffled_full")]
    for metric in ("JoySad_y", "JoySur_y"):
        fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
        for ax, (A, B) in zip(axes, pairs):
            for crit, mk in (("relaxed", "o"), ("normal", "s"), ("strict", "^")):
                d = R[(R.A == A) & (R.B == B) & (R.criterion == crit) & (R.metric == metric)].sort_values("iteration")
                ax.errorbar(d.iteration, d["diff"], yerr=[d["diff"] - d.ci_low, d.ci_high - d["diff"]],
                            marker=mk, capsize=2, label=crit)
            ax.axhline(0, color="0.7", lw=1)
            ax.set_title(f"{LABEL.get(A,A)}\n− {LABEL.get(B,B)}", fontsize=9)
            ax.set_xlabel("Iteration")
        axes[0].set_ylabel(f"Difference in {metric}")
        axes[0].legend(fontsize=8)
        fig.suptitle(f"Robustness across validity criteria ({metric}, all-valid trials)")
        fig.tight_layout()
        save(fig, P2A2 / f"figures/wat/robustness_{metric}")


def plot_if():
    S = pd.read_csv(P2A2 / "analysis/if/summary_by_type.csv")
    types = ["all", "coord_copy", "coord_describe", "range_number", "multi_item"]
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.5), sharex=True, sharey=True)
    for i, metric in enumerate(("relaxed", "format_only")):
        for ax, t in zip(axes[i], types):
            for c in CONDITIONS:
                d = with_base(S[S.type == t].rename(columns={"relaxed": "relaxed"}))
                # baseline rows duplicated
                bb = S[(S.model == "baseline") & (S.type == t)].copy(); bb.model = c
                d = pd.concat([S[(S.model == c) & (S.type == t)], bb]).sort_values("iteration")
                ax.plot(d.iteration, d[metric], color=COLOR[c], ls=LS[c], marker=MK[c], mfc=mfill(c),
                        label=LABEL[c])
            ax.set_title(f"{t}\n({metric})", fontsize=9); ax.set_ylim(-0.02, 1.05)
            if i == 1:
                ax.set_xlabel("Iteration")
    axes[0, 0].set_ylabel("Rate"); axes[1, 0].set_ylabel("Rate")
    axes[0, 0].legend(fontsize=6)
    fig.suptitle("Instruction-following by item type")
    fig.tight_layout()
    save(fig, P2A2 / "figures/if/if_by_type")

    # abs ratio (coord items) — magnitude bias
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for c in CONDITIONS:
        d = with_base(S[S.type == "all"]); d = d[d.model == c].sort_values("iteration")
        ax.plot(d.iteration, d.mean_abs_ratio, color=COLOR[c], ls=LS[c], marker=MK[c], mfc=mfill(c),
                label=LABEL[c])
    ax.axhline(1.0, color="black", ls=":", lw=1)
    ax.set_xlabel("Iteration"); ax.set_ylabel("Mean |pred| / |true| (parsed coords/range)")
    ax.set_title("Numeric magnitude bias on IF items with clear numeric targets")
    ax.legend(fontsize=8)
    save(fig, P2A2 / "figures/if/magnitude_bias")


def plot_rating_audit():
    C = pd.read_csv(P2A2 / "analysis/rating_audit/cell_summaries.csv")
    # bar chart 2x2
    order = ["old_test__old_prompt", "old_test__new_prompt", "new_test__old_prompt", "new_test__new_prompt"]
    labels = ["Old Test\nOld prompt", "Old Test\nNew prompt", "New Test\nOld prompt", "New Test\nNew prompt"]
    C = C.set_index("cell").loc[order]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, key, ylab in zip(axes, ("mean_dim_pearson", "zero_rate_cells", "prop_all_zero_items"),
                              ("Mean per-dim Pearson r", "Zero-output rate (cells)", "All-zero items (proportion)")):
        ax.bar(range(4), C[key], color=["#4C78A8", "#E45756", "#4C78A8", "#E45756"])
        ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel(ylab)
        for i, v in enumerate(C[key]):
            ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    fig.suptitle("Baseline rating audit: word set × prompt (untrained model)")
    fig.tight_layout()
    save(fig, P2A2 / "figures/rating_audit/baseline_2x2")


def plot_transfer():
    T = pd.read_csv(P2A2 / "analysis/transfer/sm11_test_transfer_summary.csv")
    Z = pd.read_csv(P2A2 / "analysis/transfer/sm11_test_zero_rates.csv")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for j, sub in enumerate(("sel4", "unsel7", "own")):
        for c in CONDITIONS:
            d = with_base(T[T.subset == sub]); d = d[d.model == c].sort_values("iteration")
            axes[0, j].plot(d.iteration, d.mean_dim_pearson, color=COLOR[c], ls=LS[c], marker=MK[c],
                            mfc=mfill(c), label=LABEL[c])
            axes[1, j].plot(d.iteration, d.mae, color=COLOR[c], ls=LS[c], marker=MK[c], mfc=mfill(c))
        axes[0, j].set_title({"sel4": "Selected 4", "unsel7": "Unselected 7", "own": "All 11"}[sub])
        axes[1, j].set_xlabel("Iteration")
    axes[0, 0].set_ylabel("Mean per-dim Pearson r"); axes[1, 0].set_ylabel("MAE")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Cross-task SM11 transfer on Test (re-organised)")
    fig.tight_layout()
    save(fig, P2A2 / "figures/transfer/sm11_sel4_unsel7")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for c in CONDITIONS:
        d = with_base(Z); d = d[d.model == c].sort_values("iteration")
        ax.plot(d.iteration, d.zero_rate_cells, color=COLOR[c], ls=LS[c], marker=MK[c], mfc=mfill(c),
                label=LABEL[c])
    ax.set_xlabel("Iteration"); ax.set_ylabel("Zero-output rate (SM11 Test cells)")
    ax.set_title("Zero-output rate on common SM11 Test evaluation")
    ax.legend(fontsize=8)
    save(fig, P2A2 / "figures/transfer/sm11_zero_rates")


def plot_pattern():
    P = pd.read_csv(P2A2 / "analysis/wat/pattern_decomposition.csv")
    P = P[P.criterion == "relaxed"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for c in CONDITIONS:
        d = P[P.model == c].sort_values("iteration")
        axes[0].plot(d.iteration, d.delta_Joy_y, color=COLOR[c], ls=LS[c], marker=MK[c], mfc=mfill(c),
                     label=LABEL[c])
        axes[1].plot(d.iteration, d.delta_Sadness_y, color=COLOR[c], ls=LS[c], marker=MK[c], mfc=mfill(c),
                     label=LABEL[c])
    for ax, t in zip(axes, ("Δ Joy y (vs baseline)", "Δ Sadness y (vs baseline)")):
        ax.axhline(0, color="0.7", lw=1); ax.set_xlabel("Iteration"); ax.set_title(t)
    axes[0].legend(fontsize=7)
    fig.suptitle("Decomposition of Joy−Sadness y change")
    fig.tight_layout()
    save(fig, P2A2 / "figures/wat/pattern_joy_sadness_deltas")


def main():
    plot_word_coords()
    plot_joysur_curves()
    plot_relative()
    plot_spatial()
    plot_robustness()
    plot_pattern()
    plot_if()
    plot_rating_audit()
    plot_transfer()
    print("figures ->", P2A2 / "figures")


if __name__ == "__main__":
    main()
