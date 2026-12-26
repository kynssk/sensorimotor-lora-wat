"""Seed-level paired contrasts. Trials are not the unit of inference."""

import numpy as np
from scipy import stats


def holm(pvals):
    """Holm step-down adjusted p-values, original order. Finite p-values only."""
    pvals = [float(p) for p in pvals]
    if any(not np.isfinite(p) for p in pvals):
        raise ValueError("Holm requires every p-value in the family to be finite")
    m = len(pvals)
    order = sorted(range(m), key=lambda i: (pvals[i], i))
    adj = [None] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def paired_summary(diff):
    """Two-sided paired t summary of seed-level differences. No imputation.

    Cohen's dz is mean(diff) / sd(diff) with the sample sd (ddof=1).
    A zero sample sd leaves t, the CI, the p-value, and dz undefined.
    """
    diff = np.asarray(diff, float)
    diff = diff[np.isfinite(diff)]
    n = int(len(diff))
    out = {"n": n, "mean": np.nan, "sd": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan,
           "t": np.nan, "df": n - 1 if n else np.nan, "p": np.nan, "dz": np.nan,
           "n_positive": int((diff > 0).sum()) if n else 0,
           "n_negative": int((diff < 0).sum()) if n else 0,
           "n_zero": int((diff == 0).sum()) if n else 0,
           "undefined_reason": ""}
    if n < 2:
        out["undefined_reason"] = "fewer than 2 seeds"
        return out
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1))
    out["mean"] = mean
    out["sd"] = sd
    if sd == 0:
        out["undefined_reason"] = "sample sd is 0"
        return out
    se = sd / np.sqrt(n)
    tcrit = float(stats.t.ppf(0.975, n - 1))
    tstat = mean / se
    # ttest_1samp is the paired test of differences against 0.
    p = float(stats.ttest_1samp(diff, 0.0).pvalue)
    out.update(se=se, ci_low=mean - tcrit * se, ci_high=mean + tcrit * se,
               t=float(tstat), df=n - 1, p=p, dz=mean / sd)
    return out


def family_table(rows):
    """rows: list of paired_summary dicts, one per pre-specified contrast, in family order."""
    defined = [np.isfinite(r["p"]) for r in rows]
    holm_applied = all(defined) and len(rows) > 0
    adj = holm([r["p"] for r in rows]) if holm_applied else [np.nan] * len(rows)
    out = []
    for r, a in zip(rows, adj):
        item = dict(r)
        item["holm_p"] = a
        item["holm_applied"] = holm_applied
        item["family_size"] = len(rows)
        out.append(item)
    return out
