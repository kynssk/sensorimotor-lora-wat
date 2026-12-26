"""OI-13: Holm correction for the pairwise-common-trial sensitivity analysis (supplementary, added at the
manuscript stage).

The saved files phase2b/analysis/experimental/tests_sensitivity_{family}_{criterion}_pairwise_{A}_{B}.csv
each contain one defined contrast (the other three rows have n = 0), so their holm_p column is NaN.
Here the four uncorrected p-values of one criterion x seed set are collected into one family of four
contrasts and Holm-adjusted with the same function as the original analysis
(phase2b/scripts/seed_stats.py: holm). No other test is run; the t-tests themselves are the saved ones.
If any of the four p-values is missing, the family is not shrunk: Holm is not applied and this is reported.
Saved files are not modified. Output: manuscript_supplement/analysis/oi13_holm_pairwise/.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "phase2b/analysis/experimental"
OUT = ROOT / "manuscript_supplement" / "analysis" / "oi13_holm_pairwise"
sys.path.insert(0, str(ROOT / "phase2b/scripts"))
from seed_stats import holm  # noqa: E402  (read-only import of the original Holm implementation)

CONTRASTS = [("sm_reduced", "shuffled_reduced"), ("sm_reduced", "control_a"),
             ("sm_reduced", "control_b"), ("sm_full", "shuffled_full")]
FAMILIES = {"confirmatory_s2_s5": ["s2", "s3", "s4", "s5"], "all_s1_s5": ["s1", "s2", "s3", "s4", "s5"]}
CRITERIA = ["relaxed", "normal", "strict"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for fam, seeds in FAMILIES.items():
        for crit in CRITERIA:
            fam_rows = []
            for a, b in CONTRASTS:
                stem = f"sensitivity_{fam}_{crit}_pairwise_{a}_{b}"
                t = pd.read_csv(EXP / f"tests_{stem}.csv")
                r = t[t.contrast == f"{a} - {b}"]
                assert len(r) == 1, stem
                r = r.iloc[0]
                d = pd.read_csv(EXP / f"differences_{stem}.csv")
                d = d[d.seed.isin(seeds)]
                ntr = d.set_index("seed").n_trials.reindex(seeds)
                fam_rows.append({
                    "seed_set": fam, "seeds": "-".join([seeds[0], seeds[-1]]), "criterion": crit,
                    "trial_set": "pairwise common trials", "contrast": f"{a} - {b}", "A": a, "B": b,
                    "n_seeds": int(r.n), "mean_diff": r["mean"], "ci_low_uncorrected": r.ci_low,
                    "ci_high_uncorrected": r.ci_high, "t": r.t, "df": r.df, "dz": r.dz,
                    "n_positive": int(r.n_positive), "n_negative": int(r.n_negative),
                    "p_uncorrected": r.p, "saved_holm_p": r.holm_p,
                    "trials_per_seed": "; ".join(f"{s}:{int(v)}" for s, v in ntr.items() if pd.notna(v)),
                    "min_trials_per_seed": int(ntr.min()), "source_test_file": f"phase2b/analysis/experimental/tests_{stem}.csv",
                })
            ps = [fr["p_uncorrected"] for fr in fam_rows]
            complete = all(np.isfinite(p) for p in ps)
            adj = holm(ps) if complete else [np.nan] * len(ps)
            for fr, h in zip(fam_rows, adj):
                fr["holm_p_family4"] = h
                fr["holm_family"] = f"{fam} x {crit} x pairwise (4 contrasts)"
                fr["holm_applied"] = complete
                fr["note"] = ("Holm over the 4 contrasts; supplementary correction added at the manuscript stage"
                              if complete else "missing p-value in family; Holm not applied (family not reduced)")
                rows.append(fr)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "pairwise_holm_family4.csv", index=False, float_format="%.10g")
    show = out[["seed_set", "criterion", "contrast", "n_seeds", "min_trials_per_seed", "t", "p_uncorrected",
                "holm_p_family4", "holm_applied"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
