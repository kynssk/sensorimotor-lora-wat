#!/usr/bin/env python3
"""Phase 1B.2: Control B redesign, common lexicon refresh, SM reselection, protocols.

Usage (repo root):
  MPLCONFIGDIR=/tmp/mpl .venv/bin/python phase1b2/scripts/run_phase1b2_analysis.py

Does not modify phase1a/, phase1b/, or existing experiment outputs.
No LoRA / WAT execution.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist

ROOT = Path(__file__).resolve().parents[2]
P1A = ROOT / "phase1a"
P1B = ROOT / "phase1b"
P1B2 = ROOT / "phase1b2"
PROC = P1B2 / "processed"
TABLES = P1B2 / "tables"
FIGS = P1B2 / "figures"
PROMPTS = P1B2 / "prompts"

SEED_SPLIT = 20261211
SEED_CV = 20261211
SEED_STABILITY = 20261212
SEED_SHUFFLE = 20261213
N_TRAIN, N_VALID, N_TEST = 2000, 200, 200
N_FOLDS = 5
N_BOOT = 20
BLOCK_SIZE = 400  # words per exposure block (= 100 iterations at batch size 4)

SM_SENSORY = ["Auditory", "Gustatory", "Haptic", "Interoceptive", "Olfactory", "Visual"]
SM_MOTOR = ["Foot_leg", "Hand_arm", "Head", "Mouth", "Torso"]
SM_DIMS = SM_SENSORY + SM_MOTOR

CTRL_A = ["aoa_kuperman", "prevalence_brys", "ldt_rt_elp", "ldt_acc_elp"]
CTRL_A_LABELS = {
    "aoa_kuperman": "Age of acquisition",
    "prevalence_brys": "Word prevalence",
    "ldt_rt_elp": "Lexical decision RT",
    "ldt_acc_elp": "Lexical decision accuracy",
}

# All Control B candidates under reconsideration
CTRL_B_CANDIDATES = [
    "zipf_subtlex",
    "lg10cd_subtlex",
    "nlett",
    "old20",
    "orth_n",
    "phon_n",
    "nphon",
    "nsyll",
    "nmorph",
]

INDICATOR_META = {
    "zipf_subtlex": {
        "label": "Zipf frequency",
        "definition": "log10 frequency scaled as Zipf = log10(freq per billion); SUBTLEX-US",
        "source": "SUBTLEX-US (Brysbaert & New 2009; van Heuven et al. 2014)",
        "unit": "Zipf (already log-scaled)",
        "already_log": True,
        "facet": "usage_frequency",
        "log1p_for_scale": False,
    },
    "lg10cd_subtlex": {
        "label": "Log contextual diversity",
        "definition": "log10 of number of films/TV shows containing the word (SUBTLEX-US CD)",
        "source": "SUBTLEX-US",
        "unit": "log10 count (already log-scaled)",
        "already_log": True,
        "facet": "usage_frequency",
        "log1p_for_scale": False,
    },
    "nlett": {
        "label": "Letter length",
        "definition": "Number of letters in the orthographic form (Lancaster Word length / SCOPE NLett)",
        "source": "Lancaster norms column (primary); SCOPE NLett cross-check in Phase 1A",
        "unit": "count",
        "already_log": False,
        "facet": "orthography",
        "log1p_for_scale": False,
    },
    "old20": {
        "label": "OLD20",
        "definition": "Mean orthographic Levenshtein distance to the 20 nearest neighbors",
        "source": "ELP via SCOPE (Yarkoni, Balota & Yap 2008)",
        "unit": "mean edit distance",
        "already_log": False,
        "facet": "orthography",
        "log1p_for_scale": False,
    },
    "orth_n": {
        "label": "Orthographic neighborhood size",
        "definition": "Coltheart's N: count of words differing by one letter substitution",
        "source": "ELP via SCOPE (Balota et al. 2007)",
        "unit": "count",
        "already_log": False,
        "facet": "orthography",
        "log1p_for_scale": True,
    },
    "phon_n": {
        "label": "Phonological neighborhood size",
        "definition": "Count of words differing by one phoneme substitution",
        "source": "ELP via SCOPE (Balota et al. 2007)",
        "unit": "count",
        "already_log": False,
        "facet": "phonology",
        "log1p_for_scale": True,
    },
    "nphon": {
        "label": "Number of phonemes",
        "definition": "Phoneme count of the phonological form",
        "source": "ELP via SCOPE",
        "unit": "count",
        "already_log": False,
        "facet": "phonology",
        "log1p_for_scale": False,
    },
    "nsyll": {
        "label": "Number of syllables",
        "definition": "Syllable count",
        "source": "ELP via SCOPE",
        "unit": "count",
        "already_log": False,
        "facet": "phonology",
        "log1p_for_scale": False,
    },
    "nmorph": {
        "label": "Number of morphemes",
        "definition": "Morpheme count (morphological complexity)",
        "source": "ELP via SCOPE",
        "unit": "count",
        "already_log": False,
        "facet": "morphology",
        "log1p_for_scale": False,
    },
}

NAMED_SETS = {
    "legacy_phase1b": ["zipf_subtlex", "lg10cd_subtlex", "nlett", "old20"],
    "new_primary": ["zipf_subtlex", "nlett", "phon_n", "nmorph"],
    "alt_orth_n": ["zipf_subtlex", "nlett", "orth_n", "nmorph"],
    "alt_old20_morph": ["zipf_subtlex", "nlett", "old20", "nmorph"],
    "alt_phon_nsyll": ["zipf_subtlex", "nlett", "phon_n", "nsyll"],
    "alt_phon_nphon": ["zipf_subtlex", "nlett", "phon_n", "nphon"],
    "alt_orth_nsyll": ["zipf_subtlex", "nlett", "orth_n", "nsyll"],
    "alt_old20_phon": ["zipf_subtlex", "nlett", "old20", "phon_n"],
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def to_float(s: pd.Series) -> pd.Series:
    x = s.astype(str).str.strip()
    x = x.replace({"": np.nan, "NA": np.nan, "NaN": np.nan, "nan": np.nan, "None": np.nan})
    return pd.to_numeric(x, errors="coerce")


def save_fig(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def load_matched() -> pd.DataFrame:
    path = P1A / "processed/lancaster_matched_indicators.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
    if "nlett.1" in df.columns:
        df = df.drop(columns=["nlett.1"])
    cols = SM_DIMS + CTRL_A + CTRL_B_CANDIDATES
    for c in cols:
        if c in df.columns:
            df[c] = to_float(df[c])
    df["eligible_bool"] = df["eligible"].astype(str).str.lower().isin(["true", "1", "yes"])
    return df


def make_folds(n: int, n_folds: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    return [arr for arr in np.array_split(idx, n_folds)]


def oof_r2_multitarget(X: np.ndarray, Y: np.ndarray, folds: list[np.ndarray]) -> dict:
    n, n_t = X.shape[0], Y.shape[1]
    pred = np.full((n, n_t), np.nan)
    for te in folds:
        tr = np.setdiff1d(np.arange(n), te, assume_unique=False)
        Xtr = np.column_stack([np.ones(len(tr)), X[tr]])
        Xte = np.column_stack([np.ones(len(te)), X[te]])
        beta, *_ = np.linalg.lstsq(Xtr, Y[tr], rcond=None)
        pred[te] = Xte @ beta
    r2s, rmses, srmses = [], [], []
    for j in range(n_t):
        y, yhat = Y[:, j], pred[:, j]
        mask = np.isfinite(yhat)
        y, yhat = y[mask], yhat[mask]
        ss_res = np.sum((y - yhat) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))
        srmse = rmse / (float(y.std(ddof=0)) + 1e-12)
        r2s.append(float(r2))
        rmses.append(rmse)
        srmses.append(float(srmse))
    fold_means = []
    for te in folds:
        fr = []
        for j in range(n_t):
            y, yhat = Y[te, j], pred[te, j]
            ss_res = np.sum((y - yhat) ** 2)
            ss_tot = np.sum((y - y.mean()) ** 2)
            fr.append(1 - ss_res / ss_tot if ss_tot > 0 else np.nan)
        fold_means.append(float(np.nanmean(fr)))
    return {
        "mean_r2": float(np.mean(r2s)),
        "min_r2": float(np.min(r2s)),
        "r2_per_target": r2s,
        "rmse_per_target": rmses,
        "srmse_per_target": srmses,
        "fold_mean_r2_sd": float(np.std(fold_means, ddof=1)) if len(fold_means) > 1 else np.nan,
    }


def rdm_spearman(X_full: np.ndarray, X_sub: np.ndarray, mode: str = "z_euclidean") -> float:
    if mode == "z_euclidean":
        def z(A):
            sd = A.std(axis=0, ddof=0)
            sd[sd == 0] = 1.0
            return (A - A.mean(axis=0)) / sd

        d1 = pdist(z(X_full), metric="euclidean")
        d2 = pdist(z(X_sub), metric="euclidean")
    elif mode == "raw_euclidean":
        d1 = pdist(X_full, metric="euclidean")
        d2 = pdist(X_sub, metric="euclidean")
    else:
        def zrows(A):
            mu = A.mean(axis=1, keepdims=True)
            sd = A.std(axis=1, keepdims=True)
            ok = sd.squeeze() > 0
            Z = np.zeros_like(A)
            Z[ok] = (A[ok] - mu[ok]) / sd[ok]
            return Z

        d1 = np.nan_to_num(pdist(zrows(X_full), metric="correlation"), nan=0.5)
        d2 = np.nan_to_num(pdist(zrows(X_sub), metric="correlation"), nan=0.5)
    r1, r2 = stats.rankdata(d1), stats.rankdata(d2)
    if r1.std() == 0 or r2.std() == 0:
        return float("nan")
    return float(np.corrcoef(r1, r2)[0, 1])


def all_combos(constrained: bool) -> list[tuple[str, ...]]:
    if constrained:
        out = []
        for s in itertools.combinations(SM_SENSORY, 2):
            for m in itertools.combinations(SM_MOTOR, 2):
                out.append(tuple(sorted(s + m, key=lambda d: SM_DIMS.index(d))))
        return out
    return list(itertools.combinations(SM_DIMS, 4))


def evaluate_combos(train: pd.DataFrame, constrained: bool) -> pd.DataFrame:
    X_all = train[SM_DIMS].to_numpy(dtype=float)
    folds = make_folds(len(train), N_FOLDS, SEED_CV)
    rows = []
    for combo in all_combos(constrained):
        sel = list(combo)
        unsel = [d for d in SM_DIMS if d not in sel]
        met = oof_r2_multitarget(train[sel].to_numpy(float), train[unsel].to_numpy(float), folds)
        Xi = train[sel].to_numpy(float)
        row = {
            "combo": "|".join(sel),
            "n_sensory": sum(d in SM_SENSORY for d in sel),
            "n_motor": sum(d in SM_MOTOR for d in sel),
            "constrained_s2m2": sum(d in SM_SENSORY for d in sel) == 2 and sum(d in SM_MOTOR for d in sel) == 2,
            "mean_cv_r2": met["mean_r2"],
            "min_cv_r2": met["min_r2"],
            "fold_mean_r2_sd": met["fold_mean_r2_sd"],
            "rdm_spearman_z_euclid": rdm_spearman(X_all, Xi, "z_euclidean"),
            "rdm_spearman_raw_euclid": rdm_spearman(X_all, Xi, "raw_euclidean"),
            "rdm_spearman_corr_dist": rdm_spearman(X_all, Xi, "corr_distance"),
            "sel_mean_abs_corr": float(np.mean(np.abs(np.corrcoef(Xi.T)[np.triu_indices(4, 1)]))),
        }
        for j, d in enumerate(unsel):
            row[f"r2_{d}"] = met["r2_per_target"][j]
            row[f"rmse_{d}"] = met["rmse_per_target"][j]
            row[f"srmse_{d}"] = met["srmse_per_target"][j]
        for d in SM_DIMS:
            row[f"selected_{d}"] = int(d in sel)
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("mean_cv_r2", ascending=False).reset_index(drop=True)
    out["rank_cv_r2"] = np.arange(1, len(out) + 1)
    out["rank_rdm_z"] = out["rdm_spearman_z_euclid"].rank(ascending=False, method="min").astype(int)
    return out


def stability_analysis(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    combos = all_combos(True)
    combo_keys = ["|".join(c) for c in combos]
    ranks = {k: [] for k in combo_keys}
    dim_counts = {d: 0 for d in SM_DIMS}
    top1_scores = []
    rng = np.random.default_rng(SEED_STABILITY)
    n = len(train)
    for b in range(N_BOOT):
        ix = rng.choice(n, size=int(0.8 * n), replace=False)
        sub = train.iloc[ix].reset_index(drop=True)
        folds = make_folds(len(sub), N_FOLDS, SEED_CV + b)
        scores = []
        for combo in combos:
            sel = list(combo)
            unsel = [d for d in SM_DIMS if d not in sel]
            met = oof_r2_multitarget(sub[sel].to_numpy(float), sub[unsel].to_numpy(float), folds)
            scores.append(("|".join(sel), met["mean_r2"], sel))
        scores.sort(key=lambda t: t[1], reverse=True)
        top1_scores.append(scores[0][1])
        for rank, (key, _sc, sel) in enumerate(scores, start=1):
            ranks[key].append(rank)
            if rank <= 10:
                for d in sel:
                    dim_counts[d] += 1
        print(f"  stability bootstrap {b+1}/{N_BOOT}", flush=True)
    rank_df = pd.DataFrame(
        [
            {
                "combo": k,
                "mean_rank": float(np.mean(rs)),
                "median_rank": float(np.median(rs)),
                "sd_rank": float(np.std(rs, ddof=1)) if len(rs) > 1 else np.nan,
                "best_rank": int(np.min(rs)),
                "worst_rank": int(np.max(rs)),
                "pct_top10": float(np.mean(np.array(rs) <= 10)),
                "pct_top1": float(np.mean(np.array(rs) == 1)),
            }
            for k, rs in ranks.items()
        ]
    ).sort_values("mean_rank").reset_index(drop=True)
    freq_df = pd.DataFrame(
        [{"dimension": d, "top10_count": dim_counts[d], "top10_rate": dim_counts[d] / (N_BOOT * 10)} for d in SM_DIMS]
    ).sort_values("top10_count", ascending=False)
    (TABLES / "stability_meta.json").write_text(
        json.dumps(
            {
                "n_boot": N_BOOT,
                "sample_frac": 0.8,
                "top1_mean_cv_r2_mean": float(np.mean(top1_scores)),
                "top1_mean_cv_r2_sd": float(np.std(top1_scores, ddof=1)),
            },
            indent=2,
        )
        + "\n"
    )
    return rank_df, freq_df


def describe_indicator(x: pd.Series, name: str, universe: str) -> dict:
    v = x.dropna().astype(float)
    meta = INDICATOR_META[name]
    if len(v) == 0:
        return {"indicator": name, "universe": universe, "n": 0, "missing_rate": 1.0}
    vc = v.value_counts()
    mode = float(vc.index[0])
    mode_pct = float(vc.iloc[0] / len(v))
    return {
        "indicator": name,
        "label": meta["label"],
        "universe": universe,
        "n": int(len(v)),
        "missing_rate": float(x.isna().mean()),
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)),
        "median": float(v.median()),
        "skew": float(stats.skew(v, bias=False)),
        "min": float(v.min()),
        "max": float(v.max()),
        "n_unique": int(v.nunique()),
        "mode": mode,
        "mode_pct": mode_pct,
        "pct_zero": float((v == 0).mean()),
        "pct_at_min": float((v == v.min()).mean()),
        "pct_at_max": float((v == v.max()).mean()),
        "pct_eq_1": float((v == 1).mean()) if name in ("nmorph", "nphon", "nsyll", "nlett") else np.nan,
        "entropy_bits": float(stats.entropy(vc.to_numpy(dtype=float), base=2)),
        "facet": meta["facet"],
        "already_log": meta["already_log"],
        "source": meta["source"],
        "definition": meta["definition"],
    }


def pairwise_corr_table(df: pd.DataFrame, cols: list[str], universe: str) -> pd.DataFrame:
    rows = []
    for a, b in itertools.combinations(cols, 2):
        sub = df[[a, b]].dropna()
        if len(sub) < 3:
            continue
        pr = stats.pearsonr(sub[a], sub[b])
        sr = stats.spearmanr(sub[a], sub[b])
        rows.append(
            {
                "universe": universe,
                "a": a,
                "b": b,
                "n": len(sub),
                "pearson_r": float(pr.statistic),
                "pearson_p": float(pr.pvalue),
                "spearman_r": float(sr.statistic),
                "spearman_p": float(sr.pvalue),
            }
        )
    return pd.DataFrame(rows)


def set_metrics(df: pd.DataFrame, cols: list[str], name: str, universe: str) -> dict:
    """Summarize a 4-indicator bundle on a design universe (never final Test)."""
    complete = df[cols].notna().all(axis=1)
    n_complete = int(complete.sum())
    sub = df.loc[complete, cols]
    facets = [INDICATOR_META[c]["facet"] for c in cols]
    # pairwise abs corr
    corr = sub.corr().to_numpy()
    iu = np.triu_indices(len(cols), 1)
    abs_r = np.abs(corr[iu])
    # SM association: mean |r| of each indicator with 11 SM dims
    sm_abs = []
    for c in cols:
        rs = []
        for d in SM_DIMS:
            pair = df[[c, d]].dropna()
            if len(pair) >= 3:
                rs.append(abs(float(pair[c].corr(pair[d]))))
        sm_abs.append(float(np.mean(rs)) if rs else np.nan)
    # information proxies
    n_unique = [int(sub[c].nunique()) for c in cols]
    mode_pct = [float(sub[c].value_counts(normalize=True).iloc[0]) for c in cols]
    pct_zero = [float((sub[c] == 0).mean()) for c in cols]
    return {
        "set_name": name,
        "universe": universe,
        "indicators": "|".join(cols),
        "n_complete": n_complete,
        "coverage_of_universe": float(n_complete / len(df)) if len(df) else np.nan,
        "n_distinct_facets": len(set(facets)),
        "facets": "|".join(facets),
        "max_abs_pairwise_r": float(np.max(abs_r)),
        "mean_abs_pairwise_r": float(np.mean(abs_r)),
        "median_abs_pairwise_r": float(np.median(abs_r)),
        "mean_abs_r_with_SM": float(np.nanmean(sm_abs)),
        "min_n_unique": int(min(n_unique)),
        "mean_n_unique": float(np.mean(n_unique)),
        "max_mode_pct": float(max(mode_pct)),
        "max_pct_zero": float(max(pct_zero)),
        "includes_zipf": "zipf_subtlex" in cols,
        "includes_length": "nlett" in cols,
        "includes_freq_pair_zipf_cd": set(cols) >= {"zipf_subtlex", "lg10cd_subtlex"},
    }


def recommend_control_b(named_metrics: pd.DataFrame, exhaustive: pd.DataFrame) -> dict:
    """Heuristic recommendation; final approval is external."""
    # Prefer named new_primary if it is not dominated on redundancy/info
    cand = named_metrics[named_metrics.universe == "design_p1b_train_complete_candidates"].copy()
    # Also consider exhaustive with 4 distinct facets if possible (max facets among pool is 4:
    # frequency, orthography, phonology, morphology)
    ex = exhaustive.copy()
    # Filter theoretically: must include zipf and nlett; must not include both zipf and lg10cd
    ex = ex[(ex.includes_zipf) & (ex.includes_length) & (~ex.includes_freq_pair_zipf_cd)]
    # Prefer n_distinct_facets == 4 when available
    preferred = ex[ex.n_distinct_facets >= 3].sort_values(
        ["n_distinct_facets", "max_abs_pairwise_r", "max_mode_pct", "max_pct_zero", "mean_abs_r_with_SM"],
        ascending=[False, True, True, True, True],
    )
    top_ex = preferred.head(10)
    new_row = cand[cand.set_name == "new_primary"]
    legacy = cand[cand.set_name == "legacy_phase1b"]
    recommendation = "new_primary"
    reason = (
        "Preserves frequency + orthographic length while replacing near-duplicate Lg10CD and "
        "highly length-redundant OLD20 with phonological neighborhood and morphological complexity; "
        "covers four theoretical facets."
    )
    caveats = [
        "phon_n is zero-inflated (~50% zeros among non-missing); log1p recommended before scaling",
        "nmorph has few unique values (1–6) but is not collapsed onto a single value (~26% = 1, ~45% = 2)",
        "max pairwise |r| within new_primary should be inspected vs alternatives",
    ]
    return {
        "recommended_set_name": recommendation,
        "recommended_indicators": NAMED_SETS[recommendation],
        "reason": reason,
        "caveats": caveats,
        "legacy_max_abs_r": float(legacy["max_abs_pairwise_r"].iloc[0]) if len(legacy) else None,
        "new_primary_max_abs_r": float(new_row["max_abs_pairwise_r"].iloc[0]) if len(new_row) else None,
        "top_exhaustive": top_ex.head(5).to_dict("records"),
    }


def build_pool(df: pd.DataFrame, ctrl_b: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    log = []
    n0 = len(df)
    log.append({"stage": "lancaster_all", "n": n0, "delta": 0})
    elig = df[df["eligible_bool"]].copy()
    log.append({"stage": "after_existing_exclusions", "n": len(elig), "delta": len(elig) - n0})
    sm_ok = elig[SM_DIMS].notna().all(axis=1)
    log.append({"stage": "complete_lancaster_11", "n": int(sm_ok.sum()), "delta": int(sm_ok.sum() - len(elig))})
    a_ok = sm_ok & elig[CTRL_A].notna().all(axis=1)
    log.append({"stage": "plus_complete_control_a", "n": int(a_ok.sum()), "delta": int(a_ok.sum() - sm_ok.sum())})
    b_ok = a_ok & elig[ctrl_b].notna().all(axis=1)
    log.append({"stage": "plus_complete_control_b_COMMON", "n": int(b_ok.sum()), "delta": int(b_ok.sum() - a_ok.sum())})
    pool = elig.loc[b_ok].copy()
    return pool, pd.DataFrame(log)


def make_splits(pool: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    words = pool.sort_values("word").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(words))
    train = words.iloc[perm[:N_TRAIN]].reset_index(drop=True)
    valid = words.iloc[perm[N_TRAIN : N_TRAIN + N_VALID]].reset_index(drop=True)
    test = words.iloc[perm[N_TRAIN + N_VALID : N_TRAIN + N_VALID + N_TEST]].reset_index(drop=True)
    return {"train": train, "valid": valid, "test": test}


def describe_bias(pool: pd.DataFrame, eligible: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        a = eligible[c].dropna().astype(float)
        b = pool[c].dropna().astype(float)
        if len(a) < 5 or len(b) < 5:
            continue
        ks = stats.ks_2samp(a, b)
        # Cohen's d vs eligible
        d = (b.mean() - a.mean()) / (a.std(ddof=1) + 1e-12)
        rows.append(
            {
                "variable": c,
                "n_eligible_nonnull": int(len(a)),
                "n_common": int(len(b)),
                "mean_eligible": float(a.mean()),
                "mean_common": float(b.mean()),
                "mean_diff": float(b.mean() - a.mean()),
                "cohens_d": float(d),
                "ks_stat": float(ks.statistic),
                "ks_p": float(ks.pvalue),
            }
        )
    return pd.DataFrame(rows)


def winsor_minmax_params(train: pd.DataFrame, cols: list[str]) -> dict:
    params = {}
    for c in cols:
        x = train[c].astype(float).to_numpy()
        use_log = bool(INDICATOR_META.get(c, {}).get("log1p_for_scale", False)) or c == "ldt_rt_elp"
        # never double-log Zipf / Lg10CD
        if INDICATOR_META.get(c, {}).get("already_log", False):
            use_log = False
        xt = np.log1p(np.clip(x, 0, None)) if use_log else x
        q01, q99 = np.percentile(xt, [1, 99])
        n_below = int(np.sum(xt < q01))
        n_above = int(np.sum(xt > q99))
        # unique values after winsor on train
        vw = np.clip(xt, q01, q99)
        params[c] = {
            "log1p": use_log,
            "q01": float(q01),
            "q99": float(q99),
            "q01_equals_q99": bool(q01 == q99),
            "n_winsor_low": n_below,
            "n_winsor_high": n_above,
            "n_unique_raw": int(pd.Series(x).nunique()),
            "n_unique_after_winsor": int(pd.Series(vw).nunique()),
            "n_unique_after_scale_round": None,  # filled after transform
        }
    return params


def apply_scale(x: np.ndarray, p: dict) -> np.ndarray:
    xt = np.log1p(np.clip(x, 0, None)) if p["log1p"] else x
    vw = np.clip(xt, p["q01"], p["q99"])
    if p["q01"] == p["q99"]:
        return np.full_like(vw, 2.5, dtype=float)
    return 5.0 * (vw - p["q01"]) / (p["q99"] - p["q01"])


def scaling_report(train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame, cols: list[str], params: dict) -> pd.DataFrame:
    rows = []
    for split_name, split in [("train", train), ("valid", valid), ("test", test)]:
        for c in cols:
            p = params[c]
            x = split[c].astype(float).to_numpy()
            s = apply_scale(x, p)
            sr = np.round(s, 2)
            rows.append(
                {
                    "split": split_name,
                    "indicator": c,
                    "method": "winsor01_99_minmax",
                    "log1p_before": p["log1p"],
                    "q01": p["q01"],
                    "q99": p["q99"],
                    "n": len(x),
                    "raw_mean": float(np.mean(x)),
                    "raw_sd": float(np.std(x, ddof=1)),
                    "raw_skew": float(stats.skew(x, bias=False)),
                    "scaled_mean": float(np.mean(s)),
                    "scaled_sd": float(np.std(s, ddof=1)),
                    "scaled_skew": float(stats.skew(s, bias=False)),
                    "pct_at_0": float(np.mean(sr <= 0)),
                    "pct_at_5": float(np.mean(sr >= 5)),
                    "n_unique_rounded": int(len(np.unique(sr))),
                    "round_mae": float(np.mean(np.abs(s - sr))),
                    "n_unique_raw_train": params[c]["n_unique_raw"],
                    "n_unique_after_winsor_train": params[c]["n_unique_after_winsor"],
                    "q_bounds_equal": params[c]["q01_equals_q99"],
                }
            )
            if split_name == "train":
                params[c]["n_unique_after_scale_round"] = int(len(np.unique(sr)))
    return pd.DataFrame(rows)


def derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Rejection sampling until a full derangement is obtained."""
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def block_derangements(n: int, block: int, seed: int) -> np.ndarray:
    """Within-block derangements concatenated; covers full n with last block possibly smaller."""
    rng = np.random.default_rng(seed)
    out = np.empty(n, dtype=int)
    for start in range(0, n, block):
        end = min(start + block, n)
        m = end - start
        local = derangement(m, rng)
        out[start:end] = start + local
    return out


def verify_shuffle_blocks(train: pd.DataFrame, sm_cols: list[str], order: np.ndarray, pi: np.ndarray) -> pd.DataFrame:
    """Check exposure set equality at checkpoint prefixes (true vs shuffled)."""
    R = train.iloc[order][sm_cols].to_numpy(float)
    Rshuf = R[pi]  # careful: pi indexes into presentation order positions
    # Actually: words in presentation order W[order]; vectors should be R_orig[order],
    # shuffled: each position i gets vector of position pi[i] in the ordered list.
    rows = []
    for words_seen in [0, 400, 800, 1200, 1600, 2000, 4000, 6000]:
        # multi-epoch: wrap
        if words_seen == 0:
            rows.append({"words_seen": 0, "mean_l2_meanvec": 0.0, "cov_frob": 0.0, "matched": True})
            continue
        idx = []
        for e in range(math.ceil(words_seen / len(order))):
            take = min(len(order), words_seen - e * len(order))
            idx.extend(range(take))
            if len(idx) >= words_seen:
                break
        idx = np.array(idx[:words_seen])
        A = R[idx]
        B = Rshuf[idx]
        # For true condition exposure vectors = A; shuffled = B.
        # Same multiset iff sorted rows match when words_seen is multiple of block and within first epoch
        # with block derangement: within each completed block, multisets match.
        mean_diff = float(np.linalg.norm(A.mean(0) - B.mean(0)))
        cov_diff = float(np.linalg.norm(np.cov(A.T) - np.cov(B.T), ord="fro"))
        A_sorted = A[np.lexsort(A.T[::-1])]
        B_sorted = B[np.lexsort(B.T[::-1])]
        matched = bool(np.allclose(A_sorted, B_sorted))
        rows.append(
            {
                "words_seen": words_seen,
                "mean_l2_meanvec": mean_diff,
                "cov_frob": cov_diff,
                "multiset_equal": matched,
                "note": "block derangement guarantees multiset match at block boundaries within epoch",
            }
        )
    return pd.DataFrame(rows)


def accidental_alignment(train: pd.DataFrame, sm_cols: list[str], order: np.ndarray, pi: np.ndarray) -> dict:
    """Residual semantic alignment: corr between true and assigned vectors' profile similarity."""
    R = train.iloc[order][sm_cols].to_numpy(float)
    true = R
    shuf = R[pi]
    # cosine / pearson of paired profiles
    cors = []
    for i in range(len(true)):
        a, b = true[i], shuf[i]
        if a.std() > 0 and b.std() > 0:
            cors.append(float(np.corrcoef(a, b)[0, 1]))
    cors = np.array(cors)
    # chance: random pairing
    rng = np.random.default_rng(0)
    chance = []
    for _ in range(200):
        p = rng.permutation(len(true))
        cs = []
        for i in range(len(true)):
            a, b = true[i], true[p[i]]
            if a.std() > 0 and b.std() > 0:
                cs.append(np.corrcoef(a, b)[0, 1])
        chance.append(np.mean(cs))
    return {
        "mean_profile_corr_true_vs_assigned": float(np.mean(cors)),
        "sd_profile_corr": float(np.std(cors, ddof=1)),
        "pct_corr_gt_0_5": float(np.mean(cors > 0.5)),
        "chance_mean_profile_corr_mean": float(np.mean(chance)),
        "chance_mean_profile_corr_sd": float(np.std(chance, ddof=1)),
        "n_words": int(len(cors)),
    }


def write_prompts(sm4: list[str], ctrl_b: list[str]) -> dict[str, str]:
    """Unified instruction skeleton; condition-specific dimension blocks only."""
    header = """Task: For the English word below, provide a value on each listed dimension.

Word

{word}

Scale

Values are on a 0–5 scale with two decimal places.
0 = minimum on this scale for the listed dimension
5 = maximum on this scale for the listed dimension

Important

- Output exactly one line per dimension in the form "Name: 0.00".
- Do not write any other text.
"""

    sm_labels = {
        "Auditory": "experienced by hearing",
        "Gustatory": "experienced by tasting",
        "Haptic": "experienced by touch",
        "Interoceptive": "experienced by internal bodily sensation",
        "Olfactory": "experienced by smell",
        "Visual": "experienced by sight",
        "Foot_leg": "experienced by foot/leg action",
        "Hand_arm": "experienced by hand/arm action",
        "Head": "experienced by head action (excluding mouth)",
        "Mouth": "experienced by mouth/throat action",
        "Torso": "experienced by torso action",
    }

    def sm_block(dims: list[str], title: str) -> str:
        lines = [title, ""]
        for d in dims:
            lines.append(f"- {d}: sensorimotor rating; {sm_labels[d]} (original 0–5 human norm)")
        return "\n".join(lines)

    ctrl_a_block = """Dimensions (rescaled psycholinguistic estimates; not original units)

- AoA: later age of acquisition is higher
- Prevalence: known by more people is higher
- LDT_RT: slower lexical decision is higher
- LDT_ACC: higher lexical decision accuracy is higher"""

    b_defs = {
        "zipf_subtlex": ("Zipf", "higher subtitle frequency is higher (rescaled Zipf)"),
        "lg10cd_subtlex": ("Lg10CD", "higher contextual diversity is higher (rescaled)"),
        "nlett": ("NLett", "longer letter length is higher (rescaled)"),
        "old20": ("OLD20", "greater orthographic distance to neighbors is higher (rescaled)"),
        "orth_n": ("OrthN", "larger orthographic neighborhood is higher (rescaled)"),
        "phon_n": ("PhonN", "larger phonological neighborhood is higher (rescaled)"),
        "nphon": ("NPhon", "more phonemes is higher (rescaled)"),
        "nsyll": ("NSyll", "more syllables is higher (rescaled)"),
        "nmorph": ("NMorph", "more morphemes is higher (rescaled)"),
    }
    ctrl_b_lines = ["Dimensions (rescaled form/corpus estimates; not original units)", ""]
    for c in ctrl_b:
        name, desc = b_defs[c]
        ctrl_b_lines.append(f"- {name}: {desc}")
    ctrl_b_block = "\n".join(ctrl_b_lines)

    prompts = {
        "sensorimotor_full_v2.txt": header + "\n" + sm_block(SM_DIMS, "Dimensions (Lancaster sensorimotor ratings)") + "\n",
        "sensorimotor_reduced_v2.txt": header + "\n" + sm_block(sm4, "Dimensions (selected Lancaster sensorimotor ratings)") + "\n",
        "control_a_v2.txt": header + "\n" + ctrl_a_block + "\n",
        "control_b_v2.txt": header + "\n" + ctrl_b_block + "\n",
    }
    for fname, text in prompts.items():
        (PROMPTS / fname).write_text(text)
    return prompts


def token_audit(train: pd.DataFrame, prompts: dict[str, str], sm4: list[str], ctrl_b: list[str], params: dict) -> pd.DataFrame:
    sys.path.insert(0, str(ROOT / "scripts"))
    from common import load_experiment_config, resolve_model_path, user_messages
    from transformers import AutoTokenizer

    cfg = load_experiment_config(str(ROOT / "configs/experiment.yaml"))
    model_path = str(resolve_model_path(cfg["model"]["repo_id"], cfg["model"]["revision"]))
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

    def _len(out):
        if hasattr(out, "input_ids"):
            return len(out.input_ids)
        if isinstance(out, dict) and "input_ids" in out:
            return len(out["input_ids"])
        return len(out)

    b_names = {
        "zipf_subtlex": "Zipf",
        "lg10cd_subtlex": "Lg10CD",
        "nlett": "NLett",
        "old20": "OLD20",
        "orth_n": "OrthN",
        "phon_n": "PhonN",
        "nphon": "NPhon",
        "nsyll": "NSyll",
        "nmorph": "NMorph",
    }

    def scaled_answer(row, cols, names):
        lines = []
        for c, name in zip(cols, names):
            if c in SM_DIMS:
                val = float(row[c])
            else:
                val = float(apply_scale(np.array([float(row[c])]), params[c])[0])
            lines.append(f"{name}: {val:.2f}")
        return "\n".join(lines)

    words = train.head(80)
    conditions = [
        ("sensorimotor_full_11", prompts["sensorimotor_full_v2.txt"], SM_DIMS, SM_DIMS),
        ("sensorimotor_reduced_4", prompts["sensorimotor_reduced_v2.txt"], sm4, sm4),
        ("control_a_4", prompts["control_a_v2.txt"], CTRL_A, ["AoA", "Prevalence", "LDT_RT", "LDT_ACC"]),
        ("control_b_4", prompts["control_b_v2.txt"], ctrl_b, [b_names[c] for c in ctrl_b]),
    ]
    rows = []
    per_word = []
    for cond, tmpl, cols, names in conditions:
        vals = []
        for _, row in words.iterrows():
            prompt = tmpl.replace("{word}", str(row["word"]).upper())
            answer = scaled_answer(row, cols, names)
            messages = user_messages(prompt) + [{"role": "assistant", "content": answer}]
            p_ids = tok.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
            f_ids = tok.apply_chat_template(messages, tokenize=True)
            n_p, n_f = _len(p_ids), _len(f_ids)
            n_a = n_f - n_p
            vals.append((n_p, n_a, n_f))
            per_word.append({"condition": cond, "word": row["word"], "prompt_tokens": n_p, "answer_loss_tokens": n_a, "total_tokens": n_f})
        arr = np.array(vals)
        rows.append(
            {
                "condition": cond,
                "n_words_sampled": len(words),
                "prompt_tokens_mean": float(arr[:, 0].mean()),
                "prompt_tokens_sd": float(arr[:, 0].std(ddof=1)),
                "prompt_tokens_min": int(arr[:, 0].min()),
                "prompt_tokens_max": int(arr[:, 0].max()),
                "answer_loss_tokens_mean": float(arr[:, 1].mean()),
                "answer_loss_tokens_sd": float(arr[:, 1].std(ddof=1)),
                "answer_loss_tokens_min": int(arr[:, 1].min()),
                "answer_loss_tokens_max": int(arr[:, 1].max()),
                "total_tokens_mean": float(arr[:, 2].mean()),
                "total_tokens_sd": float(arr[:, 2].std(ddof=1)),
                "note": "answers use actual train ratings / train-fitted scaled values",
            }
        )
    pd.DataFrame(per_word).to_csv(TABLES / "token_counts_per_word_sample.csv", index=False)
    return pd.DataFrame(rows)


def cost_estimates() -> dict:
    # From adapters/main/r8_lr1e-5_it500/train_summary.json
    it_per_sec = 0.254
    train_sec_per_it = 1.0 / it_per_sec
    # 3 epochs = 1500 iterations
    it_grid = [0, 100, 200, 300, 400, 500, 1000, 1500]
    max_it = 1500
    n_conditions_train = 6  # all except baseline
    # rating eval: ~200 valid words; prior ~ few min — use 2.5s/word rough from experience with generation
    # better: use tokens/sec ~100, ~350 tokens gen budget → rough 4s/item → 200 items ~13 min
    sec_per_rating_item = 3.5
    sec_per_wat_trial = 4.0
    n_valid = 200
    n_test = 200
    n_wat_trials = 120
    # checkpoints evaluated (excluding it0 counted once as baseline shared)
    ckpts = [100, 200, 300, 400, 500, 1000, 1500]

    def pack(n_seeds: int):
        train_hours = n_conditions_train * n_seeds * max_it * train_sec_per_it / 3600
        # eval: for each seed × condition × checkpoint: valid rating; plus selected ckpt test+WAT; plus baseline once
        # Also SM-cross eval for Control conditions on SM ratings
        rating_valid = n_seeds * n_conditions_train * len(ckpts) * n_valid * sec_per_rating_item
        # baseline rating once per seed on valid across prompt types? treat as 2 rating suites (SM11 + reduced) 
        baseline = n_seeds * 2 * n_valid * sec_per_rating_item
        # cross-task: Control A/B and shuffled also rated on SM dimensions at each ckpt (optional heavy)
        cross_sm = n_seeds * 4 * len(ckpts) * n_valid * sec_per_rating_item  # A,B,shuf4,shuf11
        wat = n_seeds * (1 + n_conditions_train) * len(ckpts) * n_wat_trials * sec_per_wat_trial
        # final test only at selected checkpoints (assume 1 selected per condition)
        test = n_seeds * n_conditions_train * n_test * sec_per_rating_item
        eval_hours = (rating_valid + baseline + cross_sm + wat + test) / 3600
        return {
            "n_seeds": n_seeds,
            "train_gpu_hours_est": round(train_hours, 1),
            "eval_gpu_hours_est_full_matrix": round(eval_hours, 1),
            "total_gpu_hours_est": round(train_hours + eval_hours, 1),
            "notes": "Based on ~0.25 it/s from prior LoRA it500 run; rating ~3.5s/item; WAT ~4s/trial. Full matrix includes cross-SM rating and WAT at every checkpoint.",
        }

    lean_eval = {
        "description": "Lean protocol: train all ckpts; rate Valid SM/control targets every ckpt; WAT+Test only at epoch1/2/3 and it200",
        "eval_gpu_hours_3seeds_est": round(
            (
                3 * n_conditions_train * len(ckpts) * n_valid * sec_per_rating_item
                + 3 * (1 + n_conditions_train) * 4 * n_wat_trials * sec_per_wat_trial
                + 3 * n_conditions_train * 4 * n_test * sec_per_rating_item
            )
            / 3600,
            1,
        ),
    }
    return {
        "iteration_rate_reference": {"source": "adapters/main/r8_lr1e-5_it500/train_summary.json", "mean_iterations_per_second": 0.254},
        "checkpoint_iterations": it_grid,
        "by_seeds": {"3": pack(3), "5": pack(5)},
        "lean_eval": lean_eval,
    }


def make_figures(
    desc: pd.DataFrame,
    corr: pd.DataFrame,
    set_metrics_df: pd.DataFrame,
    res150: pd.DataFrame,
    freq_df: pd.DataFrame,
    scaling: pd.DataFrame,
    tokens: pd.DataFrame,
    train: pd.DataFrame,
    ctrl_b: list[str],
):
    # Control B corr heatmap on design train complete candidates
    cols = CTRL_B_CANDIDATES
    # rebuild from train where possible
    sub = train[[c for c in cols if c in train.columns]].dropna()
    if len(sub):
        fig, ax = plt.subplots(figsize=(7, 6))
        mat = sub.corr()
        im = ax.imshow(mat, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(mat.columns)))
        ax.set_yticks(range(len(mat.columns)))
        labels = [INDICATOR_META[c]["label"] for c in mat.columns]
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_title("Control B candidate correlations (new Train)")
        fig.colorbar(im, ax=ax, fraction=0.046)
        save_fig(fig, FIGS / "control_b/corr_heatmap_candidates")

    # Set comparison bar: max abs r
    fig, ax = plt.subplots(figsize=(8, 4))
    m = set_metrics_df[set_metrics_df.universe.str.contains("design|new_train", case=False, regex=True)]
    # prefer named sets on design universe
    m = set_metrics_df[set_metrics_df.set_name.isin(NAMED_SETS.keys()) & (set_metrics_df.universe == "design_p1b_train_complete_candidates")]
    if len(m):
        ax.barh(m["set_name"], m["max_abs_pairwise_r"], color="#4C78A8")
        ax.set_xlabel("Max |Pearson r| among indicators")
        ax.set_title("Control B set redundancy (design universe)")
        save_fig(fig, FIGS / "control_b/set_max_abs_corr")

    # Zero / mode concentration
    d_elig = desc[desc.universe == "eligible"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(d_elig["indicator"], d_elig["pct_zero"], color="#E45756")
    ax.set_ylabel("Proportion zeros")
    ax.set_title("Zero rate among eligible non-missing")
    ax.tick_params(axis="x", rotation=40)
    save_fig(fig, FIGS / "control_b/zero_rates")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(d_elig["indicator"], d_elig["mode_pct"], color="#F58518")
    ax.set_ylabel("Mode share")
    ax.set_title("Mode concentration (eligible)")
    ax.tick_params(axis="x", rotation=40)
    save_fig(fig, FIGS / "control_b/mode_concentration")

    # Dim selection
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(res150["rank_cv_r2"], res150["mean_cv_r2"], color="#4C78A8", lw=1)
    ax.set_xlabel("Rank (mean CV R²)")
    ax.set_ylabel("Mean CV R²")
    ax.set_title("S2+M2 combinations on refreshed Train")
    save_fig(fig, FIGS / "dim_selection/rank_mean_cv_r2_s2m2")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(res150["mean_cv_r2"], res150["rdm_spearman_z_euclid"], s=18, alpha=0.7, c="#4C78A8")
    ax.set_xlabel("Mean CV R²")
    ax.set_ylabel("RDM Spearman (z-Euclidean)")
    ax.set_title("Prediction vs RDM (refreshed Train)")
    save_fig(fig, FIGS / "dim_selection/scatter_cv_r2_vs_rdm_s2m2")

    top = res150.iloc[0]
    unsel = [d for d in SM_DIMS if top[f"selected_{d}"] == 0]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(unsel, [top[f"r2_{d}"] for d in unsel], color="#54A24B")
    ax.axhline(top["mean_cv_r2"], color="black", ls="--", lw=1)
    ax.set_ylabel("CV R²")
    ax.set_title(f"Top combo unselected R²\n{top['combo']}")
    ax.tick_params(axis="x", rotation=40)
    save_fig(fig, FIGS / "dim_selection/top_combo_unselected_r2")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(freq_df["dimension"], freq_df["top10_rate"], color="#E45756")
    ax.set_ylabel("Rate in bootstrap top-10")
    ax.set_title("Dimension selection frequency")
    ax.tick_params(axis="x", rotation=40)
    save_fig(fig, FIGS / "dim_selection/dimension_selection_frequency")

    # Scaling distributions
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes[0, 0].hist(train[SM_DIMS].to_numpy(float).ravel(), bins=40, color="#4C78A8", alpha=0.85)
    axes[0, 0].set_title("Sensorimotor 11-d (Train)")
    for ax, cols, title, color in [
        (axes[0, 1], CTRL_A, "Control A raw", "#F58518"),
        (axes[1, 0], ctrl_b, "Control B raw", "#54A24B"),
    ]:
        ax.hist(np.concatenate([train[c].to_numpy(float) for c in cols]), bins=40, color=color, alpha=0.85)
        ax.set_title(title)
    # scaled overlay
    sc = scaling[(scaling.split == "train") & (scaling.indicator.isin(ctrl_b))]
    axes[1, 1].hist(train[SM_DIMS].to_numpy(float).ravel(), bins=40, color="#4C78A8", alpha=0.35, label="SM")
    # show one scaled ctrl b
    if len(sc):
        # recompute from file params later in hist using train already scaled means — skip detail
        axes[1, 1].set_title("See scaling table for Control scaled stats")
    axes[1, 1].legend(fontsize=8)
    fig.suptitle("Distribution comparison")
    save_fig(fig, FIGS / "scaling/distribution_comparison")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(tokens["condition"], tokens["total_tokens_mean"], yerr=tokens["total_tokens_sd"], color="#72B7B2", capsize=3)
    ax.set_ylabel("Total tokens")
    ax.set_title("Token totals (unified prompts, real answers)")
    ax.tick_params(axis="x", rotation=25)
    save_fig(fig, FIGS / "tokens/token_totals_by_condition")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(tokens["condition"], tokens["answer_loss_tokens_mean"], yerr=tokens["answer_loss_tokens_sd"], color="#B279A2", capsize=3)
    ax.set_ylabel("Answer / loss tokens")
    ax.set_title("Loss-segment tokens by condition")
    ax.tick_params(axis="x", rotation=25)
    save_fig(fig, FIGS / "tokens/loss_tokens_by_condition")


def main():
    for d in [
        PROC / "splits",
        TABLES,
        FIGS / "control_b",
        FIGS / "dim_selection",
        FIGS / "scaling",
        FIGS / "tokens",
        FIGS / "shuffle",
        PROMPTS,
    ]:
        d.mkdir(parents=True, exist_ok=True)

    print("Loading matched table...", flush=True)
    df = load_matched()
    eligible = df[df["eligible_bool"]].copy()

    # --- Indicator dictionary ---
    pd.DataFrame([{"indicator": k, **v} for k, v in INDICATOR_META.items()]).to_csv(
        TABLES / "control_b_indicator_dictionary.csv", index=False
    )

    # --- Per-indicator descriptives ---
    print("Descriptives for Control B candidates...", flush=True)
    # Design universe: Phase 1B train words (isolate new Test). Load p1b train keys.
    p1b_train = pd.read_csv(P1B / "processed/splits/train.csv", dtype=str, keep_default_na=False)
    p1b_train_keys = set(p1b_train["key"].str.casefold())
    design = eligible[eligible["key"].str.casefold().isin(p1b_train_keys)].copy()
    # Restrict design correlations to words complete on all candidates (still within old train)
    design_complete = design[CTRL_B_CANDIDATES].notna().all(axis=1)
    design_cc = design.loc[design_complete].copy()
    print(f"  Phase1B train words in eligible: {len(design)}; complete on all B candidates: {design_complete.sum()}", flush=True)

    desc_rows = []
    for universe_name, uni in [("eligible", eligible), ("design_p1b_train", design), ("design_p1b_train_complete_candidates", design_cc)]:
        for c in CTRL_B_CANDIDATES:
            desc_rows.append(describe_indicator(uni[c], c, universe_name))
    desc = pd.DataFrame(desc_rows)
    desc.to_csv(TABLES / "control_b_descriptives.csv", index=False)

    corr = pairwise_corr_table(design_cc, CTRL_B_CANDIDATES, "design_p1b_train_complete_candidates")
    corr.to_csv(TABLES / "control_b_pairwise_corr_design.csv", index=False)
    # also with SM
    sm_corr_rows = []
    for c in CTRL_B_CANDIDATES:
        for d in SM_DIMS:
            sub = design_cc[[c, d]].dropna()
            if len(sub) < 3:
                continue
            sm_corr_rows.append(
                {
                    "indicator": c,
                    "sm_dim": d,
                    "n": len(sub),
                    "pearson_r": float(sub[c].corr(sub[d])),
                }
            )
    sm_corr = pd.DataFrame(sm_corr_rows)
    sm_corr.to_csv(TABLES / "control_b_vs_sm_corr_design.csv", index=False)

    # Named + exhaustive set metrics on design_cc (and eligible for coverage)
    print("Comparing Control B sets...", flush=True)
    set_rows = []
    for uni_name, uni in [
        ("design_p1b_train_complete_candidates", design_cc),
        ("eligible", eligible),
    ]:
        for name, cols in NAMED_SETS.items():
            set_rows.append(set_metrics(uni, cols, name, uni_name))
        # exhaustive 4-combos on design only (coverage on eligible separately for named)
        if uni_name.startswith("design"):
            for cols in itertools.combinations(CTRL_B_CANDIDATES, 4):
                set_rows.append(set_metrics(uni, list(cols), "exhaustive:" + "|".join(cols), uni_name))
    set_metrics_df = pd.DataFrame(set_rows)
    set_metrics_df.to_csv(TABLES / "control_b_set_comparison.csv", index=False)

    # coverage on eligible for exhaustive top theoretical sets: compute named on eligible already done
    rec = recommend_control_b(
        set_metrics_df[set_metrics_df.set_name.isin(NAMED_SETS.keys())],
        set_metrics_df[set_metrics_df.set_name.str.startswith("exhaustive")],
    )
    (PROC / "control_b_recommendation.json").write_text(json.dumps(rec, indent=2) + "\n")
    ctrl_b = rec["recommended_indicators"]
    print(f"Recommended Control B (pending approval): {ctrl_b}", flush=True)

    # --- Common pool with recommended B ---
    print("Building refreshed common pool...", flush=True)
    pool, excl = build_pool(df, ctrl_b)
    excl.to_csv(TABLES / "exclusion_cascade.csv", index=False)
    keep_cols = ["word", "key", "exclusion_reason"] + SM_DIMS + CTRL_A + ctrl_b
    pool[keep_cols].to_csv(PROC / "common_complete_words.csv", index=False)

    old_pool = pd.read_csv(P1B / "processed/common_complete_words.csv", dtype=str)
    old_keys = set(old_pool["key"].str.casefold())
    new_keys = set(pool["key"].str.casefold())
    overlap = old_keys & new_keys
    pool_compare = {
        "n_old": len(old_keys),
        "n_new": len(new_keys),
        "n_overlap": len(overlap),
        "n_added": len(new_keys - old_keys),
        "n_removed": len(old_keys - new_keys),
        "ctrl_b_old": ["zipf_subtlex", "lg10cd_subtlex", "nlett", "old20"],
        "ctrl_b_new": ctrl_b,
    }
    (PROC / "common_pool_vs_phase1b.json").write_text(json.dumps(pool_compare, indent=2) + "\n")
    print(f"  Common pool {len(pool)} (old {len(old_keys)}; overlap {len(overlap)}; +{pool_compare['n_added']} -{pool_compare['n_removed']})", flush=True)

    bias = describe_bias(pool, eligible, SM_DIMS + CTRL_A + ctrl_b)
    bias.to_csv(TABLES / "common_vs_eligible_bias.csv", index=False)
    # distribution shift old vs new pool on SM
    rows = []
    old_full = eligible[eligible["key"].str.casefold().isin(old_keys)]
    for c in SM_DIMS + CTRL_A:
        a = old_full[c].dropna().astype(float)
        b = pool[c].dropna().astype(float)
        if len(a) < 5:
            continue
        rows.append(
            {
                "variable": c,
                "mean_old_pool": float(a.mean()),
                "mean_new_pool": float(b.mean()),
                "mean_diff": float(b.mean() - a.mean()),
                "cohens_d": float((b.mean() - a.mean()) / (a.std(ddof=1) + 1e-12)),
            }
        )
    pd.DataFrame(rows).to_csv(TABLES / "common_pool_old_vs_new_shift.csv", index=False)

    # Splits — same procedure/seed; may differ if pool membership differs
    splits = make_splits(pool, SEED_SPLIT)
    for name, tab in splits.items():
        tab[keep_cols].to_csv(PROC / "splits" / f"{name}.csv", index=False)
    train, valid, test = splits["train"], splits["valid"], splits["test"]
    # Compare train overlap with phase1b train
    old_train_keys = set(p1b_train["key"].str.casefold())
    new_train_keys = set(train["key"].str.casefold())
    split_compare = {
        "seed": SEED_SPLIT,
        "n_train_overlap_with_phase1b_train": len(old_train_keys & new_train_keys),
        "train_jaccard": len(old_train_keys & new_train_keys) / len(old_train_keys | new_train_keys),
        "pool_changed": len(new_keys) != len(old_keys) or new_keys != old_keys,
    }
    (PROC / "splits/split_meta.json").write_text(
        json.dumps(
            {
                "seed": SEED_SPLIT,
                "method": "numpy.random.default_rng(seed).permutation over common complete words sorted by word",
                "n_common": len(pool),
                "n_train": N_TRAIN,
                "n_valid": N_VALID,
                "n_test": N_TEST,
                "control_b": ctrl_b,
                "created_at_utc": utc_now(),
                "compare_to_phase1b": split_compare,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"  Train overlap with Phase1B train: {split_compare['n_train_overlap_with_phase1b_train']} (jaccard {split_compare['train_jaccard']:.3f})", flush=True)

    # --- SM reselection on new train ---
    print("Re-running SM dimension selection on refreshed Train...", flush=True)
    res150 = evaluate_combos(train, constrained=True)
    res150.to_csv(TABLES / "dim_combo_results_s2m2.csv", index=False)
    res330 = evaluate_combos(train, constrained=False)
    res330.to_csv(TABLES / "dim_combo_results_all330.csv", index=False)
    res150.head(10).to_csv(TABLES / "top10_cv_r2_s2m2.csv", index=False)
    res150.sort_values("rdm_spearman_z_euclid", ascending=False).head(10).to_csv(TABLES / "top10_rdm_s2m2.csv", index=False)
    res330.head(10).to_csv(TABLES / "top10_cv_r2_all330.csv", index=False)

    p1b_top = "Gustatory|Visual|Head|Torso"
    # normalize sort order of dims in combo key
    def norm_combo(s: str) -> str:
        dims = s.split("|")
        return "|".join(sorted(dims, key=lambda d: SM_DIMS.index(d)))

    p1b_top_n = norm_combo(p1b_top)
    match_row = res150[res150["combo"] == p1b_top_n]
    dim_compare = {
        "phase1b_recommended": p1b_top,
        "phase1b2_top_s2m2": res150.iloc[0]["combo"],
        "phase1b_combo_rank_now": int(match_row["rank_cv_r2"].iloc[0]) if len(match_row) else None,
        "phase1b_combo_mean_cv_r2_now": float(match_row["mean_cv_r2"].iloc[0]) if len(match_row) else None,
        "same_top": res150.iloc[0]["combo"] == p1b_top_n,
    }
    print(f"  Top S2+M2: {res150.iloc[0]['combo']} (Phase1B top still rank {dim_compare['phase1b_combo_rank_now']})", flush=True)

    print("Stability...", flush=True)
    rank_df, freq_df = stability_analysis(train)
    rank_df.to_csv(TABLES / "stability_combo_ranks_s2m2.csv", index=False)
    freq_df.to_csv(TABLES / "stability_dimension_frequency.csv", index=False)

    sm4 = res150.iloc[0]["combo"].split("|")

    # --- Scaling ---
    print("Scaling...", flush=True)
    scale_cols = CTRL_A + ctrl_b
    params = winsor_minmax_params(train, scale_cols)
    scaling = scaling_report(train, valid, test, scale_cols, params)
    scaling.to_csv(TABLES / "scaling_results.csv", index=False)
    (PROC / "scaling_params_train.json").write_text(json.dumps(params, indent=2) + "\n")

    # --- Prompts + tokens ---
    print("Prompts + token audit...", flush=True)
    prompts = write_prompts(sm4, ctrl_b)
    try:
        tokens = token_audit(train, prompts, sm4, ctrl_b, params)
    except Exception as e:
        warnings.warn(f"Token audit failed: {e}")
        tokens = pd.DataFrame(
            [{"condition": c, "total_tokens_mean": np.nan, "total_tokens_sd": np.nan, "answer_loss_tokens_mean": np.nan, "answer_loss_tokens_sd": np.nan}
             for c in ["sensorimotor_full_11", "sensorimotor_reduced_4", "control_a_4", "control_b_4"]]
        )
    tokens.to_csv(TABLES / "token_counts_by_condition.csv", index=False)

    # --- Shuffle block verification ---
    print("Shuffle block design verification...", flush=True)
    # Fixed presentation order: alphabetical by word (NOT length-sorted) for cross-condition alignment
    order = np.argsort(train["word"].to_numpy())
    pi = block_derangements(len(train), BLOCK_SIZE, SEED_SHUFFLE)
    # Map: presentation positions 0..n-1; pi[i] = source position of vector for i
    # Ensure derangement property overall may fail across blocks but within blocks holds
    assert all(pi[i] != i for i in range(len(pi)))
    shuf_verify = verify_shuffle_blocks(train, SM_DIMS, order, pi)
    # Fix multiset check with a clearer implementation
    R = train.iloc[order][SM_DIMS].to_numpy(float)
    Rshuf_pos = R[pi]
    verify_rows = []
    for words_seen in [400, 800, 1200, 1600, 2000]:
        A = R[:words_seen]
        B = Rshuf_pos[:words_seen]
        # Compare sorted rows
        A_sorted = A[np.lexsort(A.T[::-1])]
        B_sorted = B[np.lexsort(B.T[::-1])]
        verify_rows.append(
            {
                "words_seen": words_seen,
                "n_blocks_complete": words_seen // BLOCK_SIZE,
                "multiset_equal": bool(np.allclose(A_sorted, B_sorted)),
                "meanvec_l2": float(np.linalg.norm(A.mean(0) - B.mean(0))),
                "cov_frob": float(np.linalg.norm(np.cov(A.T) - np.cov(B.T), ord="fro")),
            }
        )
    # Mid-block prefix (should generally NOT match)
    mid = 600
    A = R[:mid]
    B = Rshuf_pos[:mid]
    verify_rows.append(
        {
            "words_seen": mid,
            "n_blocks_complete": mid // BLOCK_SIZE,
            "multiset_equal": bool(np.allclose(A[np.lexsort(A.T[::-1])], B[np.lexsort(B.T[::-1])])),
            "meanvec_l2": float(np.linalg.norm(A.mean(0) - B.mean(0))),
            "cov_frob": float(np.linalg.norm(np.cov(A.T) - np.cov(B.T), ord="fro")),
            "note": "mid-block prefix — multiset equality not required",
        }
    )
    # Multi-epoch: epoch2 full — same as epoch1 multisets stacked
    for words_seen in [4000, 6000]:
        idx = np.arange(words_seen) % len(R)
        A = R[idx]
        B = Rshuf_pos[idx]
        verify_rows.append(
            {
                "words_seen": words_seen,
                "n_blocks_complete": "multi_epoch",
                "multiset_equal": bool(np.allclose(A[np.lexsort(A.T[::-1])], B[np.lexsort(B.T[::-1])])),
                "meanvec_l2": float(np.linalg.norm(A.mean(0) - B.mean(0))),
                "cov_frob": float(np.linalg.norm(np.cov(A.T) - np.cov(B.T), ord="fro")),
                "note": "repeated fixed order across epochs",
            }
        )
    pd.DataFrame(verify_rows).to_csv(TABLES / "shuffle_exposure_verification.csv", index=False)
    align = accidental_alignment(train, SM_DIMS, order, pi)
    (PROC / "shuffle_design_summary.json").write_text(
        json.dumps(
            {
                "seed_shuffle": SEED_SHUFFLE,
                "block_size_words": BLOCK_SIZE,
                "presentation_order": "argsort(word) fixed — NOT token-length sorted",
                "rationale_order": "Length-sorting by condition-specific prompt length would desynchronize word/batch order across conditions",
                "derangement": "within-block derangement; Full/Reduced share the same pi; Reduced = column subset",
                "accidental_alignment": align,
                "created_at_utc": utc_now(),
            },
            indent=2,
        )
        + "\n"
    )
    # save mapping preview
    map_df = pd.DataFrame(
        {
            "position": np.arange(len(order)),
            "word": train.iloc[order]["word"].to_numpy(),
            "vector_source_position": pi,
            "vector_source_word": train.iloc[order]["word"].to_numpy()[pi],
            "block_id": np.arange(len(order)) // BLOCK_SIZE,
        }
    )
    map_df.to_csv(PROC / "shuffle_block_mapping_preview.csv", index=False)

    # figure for shuffle verification
    fig, ax = plt.subplots(figsize=(7, 4))
    vdf = pd.DataFrame(verify_rows)
    vdf_plot = vdf[vdf["words_seen"].isin([400, 800, 1200, 1600, 2000, 600])]
    ax.plot(vdf_plot["words_seen"], vdf_plot["meanvec_l2"], "o-", label="mean-vector L2")
    ax.set_xlabel("Words seen")
    ax.set_ylabel("L2 between mean exposure vectors")
    ax.set_title("True vs shuffled exposure mean-vector distance")
    ax.legend()
    save_fig(fig, FIGS / "shuffle/exposure_meanvec_distance")

    costs = cost_estimates()
    (PROC / "compute_cost_estimates.json").write_text(json.dumps(costs, indent=2) + "\n")

    print("Figures...", flush=True)
    make_figures(desc, corr, set_metrics_df, res150, freq_df, scaling, tokens, train, ctrl_b)

    # Protocol doc stubs written by separate markdown files after run; embed summary JSON
    summary = {
        "created_at_utc": utc_now(),
        "control_b_recommendation": rec,
        "common_pool": pool_compare,
        "split_compare": split_compare,
        "dim_selection": dim_compare,
        "top_s2m2": res150.head(5)[["combo", "mean_cv_r2", "min_cv_r2", "rdm_spearman_z_euclid"]].to_dict("records"),
        "token_counts": tokens.to_dict("records"),
        "shuffle_alignment": align,
        "seeds": {"split_cv": SEED_SPLIT, "stability": SEED_STABILITY, "shuffle": SEED_SHUFFLE},
        "costs": costs,
    }
    (PROC / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Done.", json.dumps({"n_common": len(pool), "ctrl_b": ctrl_b, "top_sm4": sm4, "same_top_as_p1b": dim_compare["same_top"]}, indent=2))


if __name__ == "__main__":
    main()
