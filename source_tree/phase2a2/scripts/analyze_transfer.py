"""Re-organise Phase 2A SM11 cross-task transfer (selected 4 vs unselected 7) + report audit notes."""

import pandas as pd
import numpy as np

from p2a2_common import CONDITIONS, P2A, P2A2, SM4, SM11

SM7 = [d for d in SM11 if d not in SM4]


def main():
    out = P2A2 / "analysis/transfer"
    out.mkdir(parents=True, exist_ok=True)
    S = pd.read_csv(P2A / "analysis/s1/rating/metrics_summary.csv")
    P = pd.read_csv(P2A / "analysis/s1/rating/metrics_per_dim.csv")
    F = pd.read_csv(P2A / "analysis/s1/rating/format_summary.csv")

    # SM11 test transfer curves
    t = S[(S.prompt == "sm11") & (S["items"] == "test") & (S.target == "true") &
          (S.subset.isin(["sel4", "unsel7", "own"]))].copy()
    t.to_csv(out / "sm11_test_transfer_summary.csv", index=False)

    # zero rates on SM11 test by model
    z = F[(F.prompt == "sm11") & (F["items"] == "test")][["model", "iteration", "strict_format_rate",
                                                           "all_dims_valid_rate"]].copy()
    # zero from metrics
    pz = P[(P.prompt == "sm11") & (P["items"] == "test") & (P.target == "true")].groupby(
        ["model", "iteration"]).zero_rate.mean().reset_index(name="zero_rate_cells")
    z = z.merge(pz, on=["model", "iteration"], how="left")
    z.to_csv(out / "sm11_test_zero_rates.csv", index=False)

    # SM reduced vs shuffled reduced delta on sel4/unsel7
    rows = []
    for it in sorted(t.iteration.unique()):
        for sub in ("sel4", "unsel7", "own"):
            a = t[(t.model == "sm_reduced") & (t.iteration == it) & (t.subset == sub)]
            b = t[(t.model == "shuffled_reduced") & (t.iteration == it) & (t.subset == sub)]
            base = t[(t.model == "baseline") & (t.iteration == 0) & (t.subset == sub)]
            if not len(a) or not len(b):
                continue
            rows.append({"iteration": it, "subset": sub,
                         "sm_red_pearson": a.mean_dim_pearson.iloc[0], "shuf_red_pearson": b.mean_dim_pearson.iloc[0],
                         "delta_sm_minus_shuf": a.mean_dim_pearson.iloc[0] - b.mean_dim_pearson.iloc[0],
                         "sm_red_mae": a.mae.iloc[0], "shuf_red_mae": b.mae.iloc[0],
                         "baseline_pearson": base.mean_dim_pearson.iloc[0] if len(base) else np.nan,
                         "sm_delta_vs_base": a.mean_dim_pearson.iloc[0] - base.mean_dim_pearson.iloc[0] if len(base) else np.nan,
                         "shuf_delta_vs_base": b.mean_dim_pearson.iloc[0] - base.mean_dim_pearson.iloc[0] if len(base) else np.nan})
    pd.DataFrame(rows).to_csv(out / "sm_reduced_vs_shuffled_transfer.csv", index=False)

    # Control A/B SM11 change vs baseline
    ctrl = []
    for c in ("control_a", "control_b", "sm_full", "shuffled_full", "sm_reduced", "shuffled_reduced"):
        for sub in ("sel4", "unsel7", "own"):
            for it in [200, 500, 1000, 1500]:
                a = t[(t.model == c) & (t.iteration == it) & (t.subset == sub)]
                base = t[(t.model == "baseline") & (t.iteration == 0) & (t.subset == sub)]
                if len(a) and len(base):
                    ctrl.append({"model": c, "iteration": it, "subset": sub,
                                 "pearson": a.mean_dim_pearson.iloc[0], "mae": a.mae.iloc[0],
                                 "baseline_pearson": base.mean_dim_pearson.iloc[0],
                                 "delta_pearson": a.mean_dim_pearson.iloc[0] - base.mean_dim_pearson.iloc[0],
                                 "zero_rate": a.zero_rate.iloc[0]})
    pd.DataFrame(ctrl).to_csv(out / "all_conditions_transfer_vs_baseline.csv", index=False)

    # Own-task vs const MAE audit (report correction)
    own = S[(S["items"] == "valid") & (S.target == "true") & (S.subset == "own")].copy()
    own["beats_const_mae"] = own.mae < own.const_mae
    own["beats_const_on_corr_only"] = True  # const has undefined r
    own.to_csv(out / "own_task_vs_const_audit.csv", index=False)
    print(own[own.iteration.isin([0, 1500])][["model", "iteration", "prompt", "mae", "const_mae",
                                               "beats_const_mae", "mean_dim_pearson"]].round(3).to_string(index=False))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
