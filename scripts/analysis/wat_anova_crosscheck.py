"""Independent numpy/scipy cross-check of the anovakun results + small extra sensitivity check (exploratory).

1. one-way RM ANOVA (sA): F, partial and generalized eta^2, Mauchly-free GG epsilon recomputed, paired t for 3 pairs
2. two-way RM ANOVA (sAB) via contrasts: A, B, A x B F values (uncorrected df)
3. sensitivity: original-criterion common trials minus the two trials (73, 109) in which the original parser
   missed a conflicting second Joy coordinate (relaxed-invalid): paired change of the y-differences.
Writes analysis/wat_reanalysis/anova/crosscheck.txt
"""

import numpy as np
import pandas as pd
from scipy import stats

from common import ROOT

D = ROOT / "analysis/wat_reanalysis/data"
OUT = ROOT / "analysis/wat_reanalysis/anova/crosscheck.txt"
lines = []


def log(s=""):
    print(s)
    lines.append(s)


def rm_oneway(m):
    n, k = m.shape
    gm = m.mean()
    ssA = n * ((m.mean(0) - gm) ** 2).sum()
    ssS = k * ((m.mean(1) - gm) ** 2).sum()
    ssE = ((m - gm) ** 2).sum() - ssA - ssS
    dfA, dfE = k - 1, (n - 1) * (k - 1)
    F = (ssA / dfA) / (ssE / dfE)
    S = np.cov(m.T)
    C = np.eye(k) - 1.0 / k
    Sc = C @ S @ C
    eps = np.trace(Sc) ** 2 / ((k - 1) * np.trace(Sc @ Sc))
    return dict(F=F, dfA=dfA, dfE=dfE, p=stats.f.sf(F, dfA, dfE), p_gg=stats.f.sf(F, dfA * eps, dfE * eps), eps_gg=eps,
                peta2=ssA / (ssA + ssE), geta2=ssA / (ssA + ssS + ssE))


log("== sA cross-check (uncorrected p and GG-corrected p) ==")
for f in sorted(D.glob("anova_input_sA_*.csv")):
    m = pd.read_csv(f).drop(columns="trial").to_numpy(float)
    r = rm_oneway(m)
    log(f"{f.stem}: n={len(m)} F({r['dfA']},{r['dfE']})={r['F']:.4f} p={r['p']:.3g} eps_GG={r['eps_gg']:.4f} "
        f"p_GG={r['p_gg']:.3g} peta2={r['peta2']:.4f} geta2={r['geta2']:.4f}")

log("\n== sAB cross-check (contrast method; uncorrected df) ==")
for f in sorted(D.glob("anova_input_sAB_*.csv")):
    t = pd.read_csv(f).drop(columns="trial").to_numpy(float)
    before, after = t[:, :3], t[:, 3:]
    A = rm_oneway(np.c_[before.mean(1), after.mean(1)])      # condition (words averaged)
    B = rm_oneway((before + after) / 2)                       # word (conditions averaged)
    AB = rm_oneway(after - before)                            # interaction = word effect on the change
    log(f"{f.stem}: A F({A['dfA']},{A['dfE']})={A['F']:.4f} | B F({B['dfA']},{B['dfE']})={B['F']:.4f} | "
        f"AxB F({AB['dfA']},{AB['dfE']})={AB['F']:.4f} p={AB['p']:.3g} eps_GG(AxB)={AB['eps_gg']:.4f}")

log("\n== sensitivity: orig common minus trials 73 and 109 ==")
tl = pd.read_csv(ROOT / "analysis/wat_reanalysis/data/trial_level_finetuned.csv")
b = pd.read_csv(D / "wide_orig_common_base.csv")
f = pd.read_csv(D / "wide_orig_common_ft.csv")
keep = ~b.trial.isin([73, 109])
b, f = b[keep], f[keep]
log(f"n = {len(b)}")
for a in "xy":
    for p, q in (("Joy", "Surprise"), ("Joy", "Sadness"), ("Surprise", "Sadness")):
        ch = (f[f"{p}_{a}"] - f[f"{q}_{a}"]).to_numpy() - (b[f"{p}_{a}"] - b[f"{q}_{a}"]).to_numpy()
        tt = stats.ttest_1samp(ch, 0)
        log(f"  {a} {p}-{q}: mean change={ch.mean():.3f} t({len(ch) - 1})={tt.statistic:.3f} p={tt.pvalue:.3g} "
            f"dz={ch.mean() / ch.std(ddof=1):.3f}")
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
