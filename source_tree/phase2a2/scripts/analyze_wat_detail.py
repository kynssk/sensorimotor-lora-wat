"""Phase 2A.2 WAT detailed analysis (exploratory; reads phase2a/analysis/s1/wat/trials.csv).

Outputs under phase2a2/analysis/wat/:
  word_coordinates.csv, word_deltas_vs_baseline.csv
  pairwise_relations.csv, surprise_relative_position.csv, relative_position_trials.csv
  spatial_spread.csv, robustness_comparisons.csv, pattern_decomposition.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from p2a2_common import CONDITIONS, CRITERIA, MODELS, PRIMARY, WORDS, dumpj, P2A, P2A2

THRESHOLDS = [1e-6, 0.01, 0.1, 0.5, 1.0]
N_BOOT = 5000


def coords(d, crit):
    v = d[d[f"valid_{crit}"]].copy()
    if crit != "relaxed":
        for w in WORDS:
            for ax in "xy":
                v[f"{w}_{ax}"] = v[f"norm_{w}_{ax}"]
    return v


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return (x.mean() - h, x.mean() + h)


def load_trials():
    return pd.read_csv(P2A / "analysis/s1/wat/trials.csv")


def word_stats(T):
    rows = []
    for (model, it), d in T.groupby(["model", "iteration"]):
        for crit in CRITERIA:
            v = coords(d, crit)
            for w in WORDS:
                for ax in "xy":
                    s = v[f"{w}_{ax}"].astype(float)
                    lo, hi = ci(s)
                    rows.append({"model": model, "iteration": it, "criterion": crit, "word": w, "axis": ax,
                                 "n": len(s), "mean": s.mean(), "sd": s.std(ddof=1), "median": s.median(),
                                 "q25": s.quantile(.25), "q75": s.quantile(.75), "min": s.min(), "max": s.max(),
                                 "ci_low": lo, "ci_high": hi, "mean_abs": s.abs().mean(),
                                 "prop_zero": (s == 0).mean(), "prop_integer": (s == s.round()).mean(),
                                 "prop_extreme_abs_ge_9": (s.abs() >= 9).mean(),
                                 "prop_extreme_abs_eq_10": (s.abs() == 10).mean(),
                                 "n_unique": s.nunique()})
                dist = np.hypot(v[f"{w}_x"].astype(float), v[f"{w}_y"].astype(float))
                lo, hi = ci(dist)
                rows.append({"model": model, "iteration": it, "criterion": crit, "word": w, "axis": "dist_origin",
                             "n": len(dist), "mean": dist.mean(), "sd": dist.std(ddof=1), "median": dist.median(),
                             "q25": dist.quantile(.25), "q75": dist.quantile(.75), "min": dist.min(), "max": dist.max(),
                             "ci_low": lo, "ci_high": hi, "mean_abs": np.nan, "prop_zero": np.nan,
                             "prop_integer": np.nan, "prop_extreme_abs_ge_9": np.nan, "prop_extreme_abs_eq_10": np.nan,
                             "n_unique": dist.nunique()})
    return pd.DataFrame(rows)


def deltas(W):
    base = W[(W.model == "baseline") & (W.criterion == "relaxed")].set_index(["word", "axis"])
    rows = []
    for _, r in W[W.criterion == "relaxed"].iterrows():
        if r.model == "baseline":
            continue
        b = base.loc[(r.word, r.axis)]
        rows.append({**r.to_dict(), "baseline_mean": b["mean"], "delta_mean": r["mean"] - b["mean"]})
    return pd.DataFrame(rows)


def pattern_decomposition(T):
    """Attribute Joy−Sadness y shrinkage to Joy down / Sadness up / both toward origin."""
    rows = []
    for crit in CRITERIA:
        b = coords(T[T.model == "baseline"], crit)
        by = {w: b[f"{w}_y"].mean() for w in WORDS}
        for (model, it), d in T[T.model != "baseline"].groupby(["model", "iteration"]):
            v = coords(d, crit)
            my = {w: v[f"{w}_y"].mean() for w in WORDS}
            djoy, dsad = my["Joy"] - by["Joy"], my["Sadness"] - by["Sadness"]
            # contribution to Δ(Joy−Sadness) = ΔJoy − ΔSadness
            rows.append({"criterion": crit, "model": model, "iteration": it,
                         "baseline_Joy_y": by["Joy"], "baseline_Sadness_y": by["Sadness"],
                         "baseline_JoySad_y": by["Joy"] - by["Sadness"],
                         "Joy_y": my["Joy"], "Sadness_y": my["Sadness"],
                         "JoySad_y": my["Joy"] - my["Sadness"],
                         "delta_Joy_y": djoy, "delta_Sadness_y": dsad,
                         "delta_JoySad_y": (my["Joy"] - my["Sadness"]) - (by["Joy"] - by["Sadness"]),
                         "contrib_Joy_down": -djoy,  # positive if Joy moved down (reduces separation if Joy was above)
                         "contrib_Sadness_up": dsad,  # positive if Sadness moved up
                         "Joy_moved_toward_0": abs(my["Joy"]) < abs(by["Joy"]),
                         "Sadness_moved_toward_0": abs(my["Sadness"]) < abs(by["Sadness"]),
                         "both_toward_0": abs(my["Joy"]) < abs(by["Joy"]) and abs(my["Sadness"]) < abs(by["Sadness"]),
                         "Joy_below_baseline": my["Joy"] < by["Joy"],
                         "Sadness_above_baseline": my["Sadness"] > by["Sadness"]})
    return pd.DataFrame(rows)


def pairwise(T):
    rows = []
    for (model, it), d in T.groupby(["model", "iteration"]):
        for crit in CRITERIA:
            v = coords(d, crit)
            if not len(v):
                continue
            jx, jy = v.Joy_x.astype(float), v.Joy_y.astype(float)
            sx, sy = v.Surprise_x.astype(float), v.Surprise_y.astype(float)
            ax, ay = v.Sadness_x.astype(float), v.Sadness_y.astype(float)
            d_js = np.hypot(jx - sx, jy - sy)
            d_ss = np.hypot(sx - ax, sy - ay)
            d_ja = np.hypot(jx - ax, jy - ay)
            rows.append({
                "model": model, "iteration": it, "criterion": crit, "n": len(v),
                "JoySur_x_mean": (jx - sx).mean(), "JoySur_y_mean": (jy - sy).mean(),
                "JoySur_x_sd": (jx - sx).std(ddof=1), "JoySur_y_sd": (jy - sy).std(ddof=1),
                "SurSad_x_mean": (sx - ax).mean(), "SurSad_y_mean": (sy - ay).mean(),
                "JoySad_x_mean": (jx - ax).mean(), "JoySad_y_mean": (jy - ay).mean(),
                "euclid_JoySur_mean": d_js.mean(), "euclid_SurSad_mean": d_ss.mean(),
                "euclid_JoySad_mean": d_ja.mean(),
                "prop_JoySur_xy_identical": ((jx == sx) & (jy == sy)).mean(),
                "prop_JoySur_y_identical": (jy == sy).mean(),
                "prop_Surprise_below_Joy": (sy < jy).mean(),
                "prop_Surprise_above_Sadness": (sy > ay).mean(),
                "prop_Surprise_strictly_between_y": float(np.mean([
                    (min(j, a) < s < max(j, a)) for j, s, a in zip(jy, sy, ay)])),
                "prop_Surprise_between_y_incl": float(np.mean([
                    (min(j, a) <= s <= max(j, a)) for j, s, a in zip(jy, sy, ay)])),
            })
    return pd.DataFrame(rows)


def relative_positions(T):
    trial_rows, summ_rows = [], []
    for (model, it), d in T.groupby(["model", "iteration"]):
        for crit in CRITERIA:
            v = coords(d, crit)
            if not len(v):
                continue
            for thr in THRESHOLDS:
                rys, ts, perp, dens, joy_above = [], [], [], [], []
                n_undef, n_joy_below = 0, 0
                for _, r in v.iterrows():
                    jx, jy, sx, sy, ax, ay = map(float, [r.Joy_x, r.Joy_y, r.Surprise_x, r.Surprise_y,
                                                         r.Sadness_x, r.Sadness_y])
                    denom = jy - ay
                    joy_above_sad = jy > ay
                    if abs(denom) < thr:
                        n_undef += 1
                        ry = np.nan
                    else:
                        ry = (sy - ay) / denom
                    rys.append(ry)
                    joy_above.append(joy_above_sad)
                    if not joy_above_sad and abs(denom) >= thr:
                        n_joy_below += 1
                    # 2D projection: Sadness=0, Joy=1
                    vx, vy = jx - ax, jy - ay
                    densq = vx * vx + vy * vy
                    if densq < thr * thr:
                        t = np.nan
                        perp_d = np.nan
                        dens.append(np.nan)
                    else:
                        dens.append(np.sqrt(densq))
                        t = ((sx - ax) * vx + (sy - ay) * vy) / densq
                        # perpendicular distance
                        cross = abs((sx - ax) * vy - (sy - ay) * vx)
                        perp_d = cross / np.sqrt(densq)
                        densq_std = perp_d / np.sqrt(densq)
                        perp.append(perp_d)
                        # store standardized later
                    ts.append(t)
                    if densq >= thr * thr:
                        trial_rows.append({"model": model, "iteration": it, "criterion": crit, "threshold": thr,
                                           "trial": int(r.trial), "R_y": ry, "t_2d": t, "perp_dist": perp_d,
                                           "perp_over_JoySad": perp_d / np.sqrt(densq) if densq >= thr * thr else np.nan,
                                           "JoySad_euclid": np.sqrt(densq) if densq >= thr * thr else np.nan,
                                           "Joy_above_Sadness": joy_above_sad, "denom_abs": abs(denom)})
                    else:
                        trial_rows.append({"model": model, "iteration": it, "criterion": crit, "threshold": thr,
                                           "trial": int(r.trial), "R_y": ry, "t_2d": t, "perp_dist": np.nan,
                                           "perp_over_JoySad": np.nan, "JoySad_euclid": np.nan,
                                           "Joy_above_Sadness": joy_above_sad, "denom_abs": abs(denom)})
                ry = np.array(rys, float)
                # mean-coordinate based R_y
                mj = v.Joy_y.mean(); ms = v.Surprise_y.mean(); ma = v.Sadness_y.mean()
                mean_ry = (ms - ma) / (mj - ma) if abs(mj - ma) >= thr else np.nan
                ok = np.isfinite(ry)
                ok_ja = ok & np.array(joy_above)
                summ_rows.append({
                    "model": model, "iteration": it, "criterion": crit, "threshold": thr, "n": len(v),
                    "n_undefined_Ry": int(n_undef), "prop_undefined_Ry": n_undef / len(v),
                    "prop_Joy_Sadness_same_height": float(np.mean(np.abs(v.Joy_y - v.Sadness_y) < thr)),
                    "prop_Joy_above_Sadness": float(np.mean(joy_above)),
                    "n_Joy_below_or_equal": int(n_joy_below + np.sum(~np.array(joy_above) & ok)),
                    "R_y_from_mean_coords": mean_ry,
                    "R_y_trial_mean": np.nanmean(ry), "R_y_trial_median": np.nanmedian(ry),
                    "R_y_trial_q25": np.nanpercentile(ry[ok], 25) if ok.any() else np.nan,
                    "R_y_trial_q75": np.nanpercentile(ry[ok], 75) if ok.any() else np.nan,
                    "R_y_trial_sd": np.nanstd(ry, ddof=1),
                    "R_y_Joy_above_only_median": np.nanmedian(ry[ok_ja]) if ok_ja.any() else np.nan,
                    "R_y_Joy_above_only_mean": np.nanmean(ry[ok_ja]) if ok_ja.any() else np.nan,
                    "prop_Ry_in_0_1": float(np.mean((ry[ok] >= 0) & (ry[ok] <= 1))) if ok.any() else np.nan,
                    "prop_Ry_near_0.5_pm_0.1": float(np.mean(np.abs(ry[ok] - 0.5) <= 0.1)) if ok.any() else np.nan,
                    "prop_Ry_gt_1": float(np.mean(ry[ok] > 1)) if ok.any() else np.nan,
                    "prop_Ry_lt_0": float(np.mean(ry[ok] < 0)) if ok.any() else np.nan,
                    "t_2d_median": np.nanmedian(ts), "t_2d_mean": np.nanmean(ts),
                    "perp_dist_mean": np.nanmean(perp) if perp else np.nan,
                    "JoySad_euclid_mean": np.nanmean(dens) if dens else np.nan,
                })
    return pd.DataFrame(trial_rows), pd.DataFrame(summ_rows)


def spatial_spread(T):
    rows = []
    for (model, it), d in T.groupby(["model", "iteration"]):
        for crit in CRITERIA:
            v = coords(d, crit)
            if not len(v):
                continue
            xs = np.column_stack([v[f"{w}_x"].astype(float) for w in WORDS])
            ys = np.column_stack([v[f"{w}_y"].astype(float) for w in WORDS])
            cx, cy = xs.mean(1), ys.mean(1)
            dists = [np.hypot(xs[:, i] - cx, ys[:, i] - cy) for i in range(3)]
            pair = []
            for i, a in enumerate(WORDS):
                for b in WORDS[i + 1:]:
                    pair.append(np.hypot(v[f"{a}_x"] - v[f"{b}_x"], v[f"{a}_y"] - v[f"{b}_y"]))
            allx = xs.ravel(); ally = ys.ravel()
            rows.append({
                "model": model, "iteration": it, "criterion": crit, "n": len(v),
                "JoySad_x_mean": (v.Joy_x - v.Sadness_x).mean(),
                "JoySad_y_mean": (v.Joy_y - v.Sadness_y).mean(),
                "JoySad_euclid_mean": np.hypot(v.Joy_x - v.Sadness_x, v.Joy_y - v.Sadness_y).mean(),
                "mean_pairwise_euclid": np.mean([p.mean() for p in pair]),
                "centroid_x_mean": cx.mean(), "centroid_y_mean": cy.mean(),
                "mean_dist_from_centroid": np.mean([d.mean() for d in dists]),
                "x_var_mean_over_trials": np.mean(xs.var(1, ddof=1)),
                "y_var_mean_over_trials": np.mean(ys.var(1, ddof=1)),
                "x_range_mean": np.mean(xs.max(1) - xs.min(1)),
                "y_range_mean": np.mean(ys.max(1) - ys.min(1)),
                "mean_dist_from_origin": np.mean(np.hypot(allx, ally).reshape(len(v), 3).mean(1)),
                "prop_coords_abs_ge_9": float(np.mean(np.abs(np.concatenate([allx, ally])) >= 9)),
                "ratio_y_var_over_x_var": np.mean(ys.var(1, ddof=1)) / max(np.mean(xs.var(1, ddof=1)), 1e-12),
            })
    return pd.DataFrame(rows)


def robustness(T):
    """Primary contrasts under 3 criteria × 3 datasets."""
    rows = []
    its = sorted(set(T.iteration) - {0})

    def get(model, it, crit):
        if model == "baseline":
            it = 0
        return coords(T[(T.model == model) & (T.iteration == it)], crit)

    def metric(v, name):
        if name == "JoySad_y":
            return (v.Joy_y - v.Sadness_y).to_numpy(float)
        if name == "JoySur_y":
            return (v.Joy_y - v.Surprise_y).to_numpy(float)
        if name == "SurSad_y":
            return (v.Surprise_y - v.Sadness_y).to_numpy(float)
        if name == "JoySad_x":
            return (v.Joy_x - v.Sadness_x).to_numpy(float)
        if name == "between_y":
            return np.array([(min(j, a) < s < max(j, a)) for j, s, a in
                             zip(v.Joy_y, v.Surprise_y, v.Sadness_y)], float)
        if name == "euclid_JoySur":
            return np.hypot(v.Joy_x - v.Surprise_x, v.Joy_y - v.Surprise_y).to_numpy(float)
        raise ValueError(name)

    # common-all per checkpoint
    common = {}
    for crit in CRITERIA:
        base = set(T[(T.model == "baseline") & T[f"valid_{crit}"]].trial)
        for it in its:
            s = set(base)
            for c in CONDITIONS:
                s &= set(T[(T.model == c) & (T.iteration == it) & T[f"valid_{crit}"]].trial)
            common[(crit, it)] = s

    for A, B in PRIMARY + [(c, "baseline") for c in CONDITIONS]:
        for it in its:
            for crit in CRITERIA:
                va, vb = get(A, it, crit), get(B, it, crit)
                sets = {
                    "all_valid": (va, vb),
                    "pairwise_common": (va[va.trial.isin(set(va.trial) & set(vb.trial))],
                                        vb[vb.trial.isin(set(va.trial) & set(vb.trial))]),
                    "common_all": (va[va.trial.isin(common[(crit, it)])],
                                   vb[vb.trial.isin(common[(crit, it)])]),
                }
                for ds, (xa_df, xb_df) in sets.items():
                    if not len(xa_df) or not len(xb_df):
                        continue
                    # align pairwise / common by trial
                    if ds != "all_valid":
                        ids = sorted(set(xa_df.trial) & set(xb_df.trial))
                        xa_df = xa_df.set_index("trial").loc[ids].reset_index()
                        xb_df = xb_df.set_index("trial").loc[ids].reset_index()
                    for m in ("JoySad_y", "JoySur_y", "SurSad_y", "JoySad_x", "between_y", "euclid_JoySur"):
                        a, b = metric(xa_df, m), metric(xb_df, m)
                        diff = a.mean() - b.mean()
                        if ds == "all_valid":
                            sa, sb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
                            se = np.sqrt(sa + sb)
                            dfw = (sa + sb) ** 2 / (sa ** 2 / (len(a) - 1) + sb ** 2 / (len(b) - 1)) if sa + sb else np.nan
                            h = stats.t.ppf(.975, dfw) * se if sa + sb else np.nan
                        else:
                            d = a - b
                            h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
                            diff = d.mean()
                        rows.append({"A": A, "B": B, "iteration": it, "criterion": crit, "dataset": ds,
                                     "metric": m, "n_A": len(a), "n_B": len(b), "mean_A": a.mean(), "mean_B": b.mean(),
                                     "diff": diff, "ci_low": diff - h, "ci_high": diff + h})
    return pd.DataFrame(rows)


def main():
    out = P2A2 / "analysis/wat"
    out.mkdir(parents=True, exist_ok=True)
    T = load_trials()
    W = word_stats(T)
    W.to_csv(out / "word_coordinates.csv", index=False)
    deltas(W).to_csv(out / "word_deltas_vs_baseline.csv", index=False)
    pattern_decomposition(T).to_csv(out / "pattern_decomposition.csv", index=False)
    pairwise(T).to_csv(out / "pairwise_relations.csv", index=False)
    trials, summ = relative_positions(T)
    trials.to_csv(out / "relative_position_trials.csv", index=False)
    summ.to_csv(out / "surprise_relative_position.csv", index=False)
    spatial_spread(T).to_csv(out / "spatial_spread.csv", index=False)
    R = robustness(T)
    R.to_csv(out / "robustness_comparisons.csv", index=False)
    dumpj({"note": "Exploratory Phase 2A.2 WAT reanalysis; single training seed.",
           "thresholds_for_Ry": THRESHOLDS, "primary_threshold": 0.01}, out / "analysis_meta.json")
    # quick print
    p = pd.read_csv(out / "pattern_decomposition.csv")
    print(p[(p.criterion == "relaxed") & (p.iteration == 1500)][
        ["model", "delta_Joy_y", "delta_Sadness_y", "delta_JoySad_y", "both_toward_0"]].round(2).to_string(index=False))
    pr = pd.read_csv(out / "pairwise_relations.csv")
    print(pr[(pr.criterion == "relaxed")][["model", "iteration", "JoySur_y_mean", "euclid_JoySur_mean",
                                            "prop_JoySur_xy_identical", "prop_Surprise_strictly_between_y"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
