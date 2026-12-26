"""English figures. PDF, SVG, and PNG. s1 is drawn differently from s2–s5.

Fixture figures are watermarked and are not results.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from p2b_common import NEW_SEEDS, P2A, P2B

SEED_COLOR = {"s1": "#000000", "s2": "#0072B2", "s3": "#D55E00", "s4": "#009E73", "s5": "#CC79A7"}


def save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def _style(seed):
    if seed == "s1":
        return {"marker": "o", "mfc": "none", "mec": SEED_COLOR["s1"], "color": SEED_COLOR["s1"], "ls": "--", "lw": 1.2}
    return {"marker": "o", "mfc": SEED_COLOR.get(seed, "#333333"), "mec": SEED_COLOR.get(seed, "#333333"),
            "color": SEED_COLOR.get(seed, "#333333"), "ls": "-", "lw": 1.2}


def fig_contrasts(diffs, tests, path, title):
    labels = list(dict.fromkeys(diffs.contrast))
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    rng = np.random.default_rng(0)
    for i, label in enumerate(labels):
        part = diffs[diffs.contrast == label]
        for _, r in part.iterrows():
            if not np.isfinite(r["diff"]):
                continue
            st = _style(r.seed)
            ax.scatter(i + float(rng.uniform(-0.08, 0.08)), r["diff"], s=46 if r.seed != "s1" else 58,
                       facecolors=st["mfc"], edgecolors=st["mec"], marker=st["marker"], linewidths=1.4, zorder=3)
        row = tests[tests.contrast == label]
        if len(row) and np.isfinite(row.iloc[0]["mean"]):
            m = float(row.iloc[0]["mean"])
            lo, hi = float(row.iloc[0]["ci_low"]), float(row.iloc[0]["ci_high"])
            ax.plot([i - 0.28, i + 0.28], [m, m], color="#222222", lw=1.6, zorder=2)
            if np.isfinite(lo) and np.isfinite(hi):
                ax.plot([i, i], [lo, hi], color="#222222", lw=1.2, zorder=2)
    ax.axhline(0, color="#888888", lw=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([c.replace(" - ", "\n− ") for c in labels], fontsize=8)
    ax.set_ylabel("Joy − Sadness y  (seed mean, relaxed)")
    ax.set_title(title)
    handles = []
    for seed in ["s1"] + NEW_SEEDS:
        st = _style(seed)
        handles.append(plt.Line2D([0], [0], marker=st["marker"], color=st["color"], mfc=st["mfc"], mec=st["mec"],
                                  lw=0, label=("s1 (exploratory)" if seed == "s1" else seed)))
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="best")
    save(fig, path)


def fig_curves(curve, path, title, value_col="value"):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    seeds = [s for s in ["s1"] + NEW_SEEDS if s in set(curve.seed)]
    for seed in seeds:
        # Mean across the six conditions is not the primary display. One line per seed for sm_reduced.
        d = curve[(curve.seed == seed) & (curve.model == "sm_reduced")].sort_values("iteration")
        d = d[np.isfinite(d[value_col].to_numpy(float))]
        if not len(d):
            continue
        st = _style(seed)
        ax.plot(d.iteration, d[value_col], marker=st["marker"], mfc=st["mfc"], mec=st["mec"], color=st["color"],
                ls=st["ls"], lw=st["lw"], label=("s1 (exploratory)" if seed == "s1" else seed))
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Joy − Sadness y")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    save(fig, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", action="store_true")
    ap.add_argument("--s1", action="store_true")
    a = ap.parse_args()
    if not a.fixture and not a.s1:
        a.fixture = a.s1 = True
    if a.fixture:
        root = P2B / "analysis/_fixture"
        diffs = pd.read_csv(root / "differences_all_s1_s5.csv")
        tests = pd.read_csv(root / "tests_all_s1_s5.csv")
        fig_contrasts(diffs, tests, P2B / "figures/_fixture/contrasts_it1500",
                      "FIXTURE — not experimental results\nJoy−Sadness y contrasts at iteration 1500")
        curve = pd.read_csv(root / "learning_curve_fixture.csv")
        fig_curves(curve, P2B / "figures/_fixture/sm_reduced_joysad_curve",
                   "FIXTURE — not experimental results\nSM reduced, Joy−Sadness y")
        print("fixture figures written")
    if a.s1:
        M = pd.read_csv(P2A / "analysis/s1/wat/metrics.csv")
        d = M[(M.criterion == "relaxed") & (M.dataset == "all_valid") & (M.model == "sm_reduced")]
        curve = d.rename(columns={"JoySad_y_mean": "value"}).assign(seed="s1")
        fig_curves(curve, P2B / "figures/code_check_s1/sm_reduced_joysad_curve",
                   "Phase 2A s1 only — new seeds have not been trained\nSM reduced, Joy−Sadness y")
        print("s1 figure written")


if __name__ == "__main__":
    main()
