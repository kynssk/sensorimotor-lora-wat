"""Cross-check supplementary tables / figure data against manuscript_audit/results_audit.csv (exact values).

Read-only. Output: analysis/supplement_crosscheck/crosscheck_results_audit.csv.
"""

import re

from supp_style import DATA_DIR, ROOT, SUPP, TAB_DIR

import pandas as pd

AUDIT = ROOT.parents[1] / "manuscript_audit/results_audit.csv"
OUT = SUPP / "analysis/supplement_crosscheck"


def main():
    ra = pd.read_csv(AUDIT, dtype=str).set_index("id")
    t6 = pd.read_csv(TAB_DIR / "tableS06_rating_performance_test_it1500.csv")
    t8 = pd.read_csv(TAB_DIR / "tableS08_wat_descriptives_it1500.csv")
    t9 = pd.read_csv(TAB_DIR / "tableS09_planned_contrasts.csv")
    f9 = pd.read_csv(DATA_DIR / "figS09a_seed_values.csv")

    def t6v(c, m, col="mean_s2_s5"):
        return float(t6[(t6.condition == c) & (t6.metric == m)][col].iloc[0])

    def t8v(q, c, col="mean_s2_s5"):
        return float(t8[(t8.quantity == q) & (t8.condition == c)][col].iloc[0])

    checks = [
        ("R01", "tableS06", t6v("sm_reduced", "mean_dim_pearson")), ("R02", "tableS06", t6v("sm_reduced", "mae")),
        ("R03", "tableS06", t6v("sm_reduced", "const_mae")), ("R04", "tableS06", t6v("shuffled_reduced", "mean_dim_pearson")),
        ("R05", "tableS06", t6v("shuffled_reduced", "mae")), ("R06", "tableS06", t6v("sm_full", "mean_dim_pearson")),
        ("R07", "tableS06", t6v("shuffled_full", "mean_dim_pearson")), ("R08", "tableS06", t6v("sm_full", "mae")),
        ("R09", "tableS06", t6v("shuffled_full", "mae")),
        ("R10-sm_full-rmse", "tableS06", t6v("sm_full", "rmse")), ("R10-control_a-rmse", "tableS06", t6v("control_a", "rmse")),
        ("R10-control_b-rmse", "tableS06", t6v("control_b", "rmse")),
        ("R10-sm_reduced-rmse", "tableS06", t6v("sm_reduced", "rmse")),
        ("R21", "tableS08", t8v("Joy - Sadness y", "sm_full", "baseline")),
        ("R24-base-Joy", "tableS08", t8v("Joy mean y", "sm_full", "baseline")),
        ("R24-base-Surprise", "tableS08", t8v("Surprise mean y", "sm_full", "baseline")),
        ("R24-base-Sadness", "tableS08", t8v("Sadness mean y", "sm_full", "baseline")),
        ("R25-shuffled_full-Joy", "tableS08", t8v("Joy mean y", "shuffled_full")),
        ("R25-shuffled_full-Sadness", "tableS08", t8v("Sadness mean y", "shuffled_full")),
        ("R25-sm_reduced-Joy", "tableS08", t8v("Joy mean y", "sm_reduced")),
        ("R25-sm_reduced-Sadness", "tableS08", t8v("Sadness mean y", "sm_reduced")),
        ("R27", "tableS08", t8v("mean pairwise distance", "sm_full", "baseline")),
        ("R28", "tableS08", t8v("mean pairwise distance", "shuffled_full")),
        ("R30", "tableS08", t8v("Joy - Surprise y", "sm_full", "baseline")),
    ]
    for c in ("sm_reduced", "shuffled_reduced", "control_a", "control_b", "sm_full", "shuffled_full"):
        checks.append((f"R31-{c}", "tableS08", t8v("Joy - Surprise y", c)))
        checks.append((f"R22-{c}", "tableS08 (mean)", t8v("Joy - Sadness y", c)))
        checks.append((f"R22-{c}#sd", "tableS08 (sd)", t8v("Joy - Sadness y", c, "sd_s2_s5")))
    rows = []
    for rid, where, val in checks:
        base_id, _, part = rid.partition("#")
        ex = ra.loc[base_id, "exact_value"]
        if part == "sd":
            ref = float(re.search(r"sd=([-\d.]+)", ex).group(1))
        elif "mean=" in ex:
            ref = float(re.search(r"mean=([-\d.]+)", ex).group(1))
        else:
            ref = float(ex)
        rows.append(dict(audit_id=rid, supplement_location=where, supplement_value=val, audit_exact_value=ref,
                         abs_diff=abs(val - ref), match=abs(val - ref) < 1e-6, claim=ra.loc[base_id, "claim"]))
    for cid in ("sm_full - shuffled_full", "sm_reduced - control_b", "sm_reduced - shuffled_reduced",
                "sm_reduced - control_a"):
        ex = ra.loc[f"R23-{cid}", "exact_value"]
        m = re.search(r"mean=([-\d.]+)", ex) or re.search(r"平均差=([-\d.]+)", ex)
        val = float(t9[(t9.seed_set.str.startswith("confirmatory")) & (t9.contrast == cid)]["mean"].iloc[0])
        ref = float(m.group(1)) if m else float("nan")
        rows.append(dict(audit_id=f"R23-{cid}", supplement_location="tableS09 (s2-s5 mean difference)",
                         supplement_value=val, audit_exact_value=ref, abs_diff=abs(val - ref),
                         match=abs(val - ref) < (1e-6 if "mean=" in ex else 0.005), claim=ra.loc[f"R23-{cid}", "claim"]))
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "crosscheck_results_audit.csv", index=False, float_format="%.10f")
    print(f"{int(d.match.sum())}/{len(d)} match")
    print(d[~d.match].to_string())


if __name__ == "__main__":
    main()
