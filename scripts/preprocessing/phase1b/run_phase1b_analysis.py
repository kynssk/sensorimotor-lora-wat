#!/usr/bin/env python3
"""Phase 1B: common lexicon, SM 4-dim selection, Control A/B design (no LoRA).

Usage (repo root):
  MPLCONFIGDIR=/tmp/mpl .venv/bin/python phase1b/scripts/run_phase1b_analysis.py
"""

from __future__ import annotations

import itertools
import json
import math
import warnings
from dataclasses import dataclass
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
PROC = P1B / "processed"
TABLES = P1B / "tables"
FIGS = P1B / "figures"
PROMPTS = P1B / "prompts"

SEED_SPLIT = 20261211
SEED_CV = 20261211
SEED_STABILITY = 20261212
N_TRAIN, N_VALID, N_TEST = 2000, 200, 200
N_FOLDS = 5
N_BOOT = 20  # stability resamples (constrained 150 only)

SM_SENSORY = ["Auditory", "Gustatory", "Haptic", "Interoceptive", "Olfactory", "Visual"]
SM_MOTOR = ["Foot_leg", "Hand_arm", "Head", "Mouth", "Torso"]
SM_DIMS = SM_SENSORY + SM_MOTOR

CTRL_A = ["aoa_kuperman", "prevalence_brys", "ldt_rt_elp", "ldt_acc_elp"]
CTRL_B = ["zipf_subtlex", "lg10cd_subtlex", "nlett", "old20"]
CTRL_A_LABELS = {
    "aoa_kuperman": "Age of acquisition",
    "prevalence_brys": "Word prevalence",
    "ldt_rt_elp": "Lexical decision RT",
    "ldt_acc_elp": "Lexical decision accuracy",
}
CTRL_B_LABELS = {
    "zipf_subtlex": "Zipf frequency",
    "lg10cd_subtlex": "Log contextual diversity",
    "nlett": "Letter length",
    "old20": "OLD20",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def to_float(s: pd.Series) -> pd.Series:
    x = s.astype(str).str.strip()
    x = x.replace({"": np.nan, "NA": np.nan, "NaN": np.nan, "nan": np.nan, "None": np.nan})
    return pd.to_numeric(x, errors="coerce")


def load_matched() -> pd.DataFrame:
    path = P1A / "processed/lancaster_matched_indicators.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
    # Prefer Lancaster-derived letter length (first nlett); drop SCOPE duplicate
    if "nlett.1" in df.columns:
        df = df.drop(columns=["nlett.1"])
    for c in SM_DIMS + CTRL_A + CTRL_B + ["nlett"]:
        if c in df.columns:
            df[c] = to_float(df[c])
    df["eligible_bool"] = df["eligible"].astype(str).str.lower().isin(["true", "1", "yes"])
    return df


def audit_special_words(df: pd.DataFrame) -> pd.DataFrame:
    specials = ["TRUE", "FALSE", "NAN", "INF", "NO", "NULL", "NA", "N/A"]
    rows = []
    for w in specials:
        hit = df[df["word"].str.casefold() == w.casefold()]
        if hit.empty:
            rows.append({"word_query": w, "found": False})
            continue
        r = hit.iloc[0]
        rows.append(
            {
                "word_query": w,
                "found": True,
                "word": r["word"],
                "key": r["key"],
                "eligible": r["eligible_bool"],
                "exclusion_reason": r["exclusion_reason"],
                "has_ctrl_a": bool(pd.notna(r[CTRL_A]).all()),
                "has_ctrl_b": bool(pd.notna(r[CTRL_B]).all()),
                "note": "kept as orthographic form; not treated as missing/boolean",
            }
        )
    return pd.DataFrame(rows)


def build_common_pool(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply exclusion cascade and complete-data filter; return pool + log."""
    log_rows = []
    n0 = len(df)
    log_rows.append({"stage": "lancaster_all", "n": n0, "delta": 0})

    elig = df[df["eligible_bool"]].copy()
    log_rows.append({"stage": "after_existing_exclusions", "n": len(elig), "delta": len(elig) - n0})

    # Complete SM (should already be complete in Lancaster)
    sm_ok = elig[SM_DIMS].notna().all(axis=1)
    elig_sm = elig[sm_ok]
    log_rows.append({"stage": "complete_lancaster_11", "n": len(elig_sm), "delta": len(elig_sm) - len(elig)})

    a_ok = elig_sm[CTRL_A].notna().all(axis=1)
    elig_a = elig_sm[a_ok]
    log_rows.append({"stage": "plus_complete_control_a", "n": len(elig_a), "delta": len(elig_a) - len(elig_sm)})

    b_ok = elig_a[CTRL_B].notna().all(axis=1)
    pool = elig_a[b_ok].copy()
    log_rows.append({"stage": "plus_complete_control_b_COMMON", "n": len(pool), "delta": len(pool) - len(elig_a)})

    # Flag problematic correspondence: none expected beyond Phase1A matching; record TRUE/FALSE etc.
    pool = pool.sort_values("word").reset_index(drop=True)
    return pool, pd.DataFrame(log_rows)


def make_splits(pool: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    assert len(pool) >= N_TRAIN + N_VALID + N_TEST
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(pool))
    idx = {
        "train": perm[:N_TRAIN],
        "valid": perm[N_TRAIN : N_TRAIN + N_VALID],
        "test": perm[N_TRAIN + N_VALID : N_TRAIN + N_VALID + N_TEST],
    }
    tables = {}
    for name, ix in idx.items():
        tables[name] = pool.iloc[ix].reset_index(drop=True)
    # disjoint
    sets = {k: set(v["key"]) for k, v in tables.items()}
    assert not (sets["train"] & sets["valid"]) and not (sets["train"] & sets["test"]) and not (sets["valid"] & sets["test"])
    return tables


def describe_bias(pool: pd.DataFrame, eligible: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cols = SM_DIMS + CTRL_A + CTRL_B
    for c in cols:
        a = eligible[c].dropna().astype(float)
        b = pool[c].dropna().astype(float)
        if len(a) > 10 and len(b) > 10:
            ks = stats.ks_2samp(a, b)
            md = float(b.mean() - a.mean())
            pooled = math.sqrt(((len(a) - 1) * a.std(ddof=1) ** 2 + (len(b) - 1) * b.std(ddof=1) ** 2) / (len(a) + len(b) - 2))
            d = md / pooled if pooled > 0 else np.nan
            rows.append(
                {
                    "variable": c,
                    "n_eligible_nonnull": len(a),
                    "n_common": len(b),
                    "mean_eligible": float(a.mean()),
                    "mean_common": float(b.mean()),
                    "mean_diff": md,
                    "cohens_d": d,
                    "ks_stat": float(ks.statistic),
                    "ks_p": float(ks.pvalue),
                }
            )
    return pd.DataFrame(rows)


def control_ab_redundancy(train: pd.DataFrame) -> pd.DataFrame:
    cols = CTRL_A + CTRL_B
    rows = []
    for i, a in enumerate(cols):
        for b in cols[i:]:
            sub = train[[a, b]].dropna()
            if len(sub) < 3:
                continue
            rp, pp = stats.pearsonr(sub[a], sub[b])
            rs, ps = stats.spearmanr(sub[a], sub[b])
            rows.append({"a": a, "b": b, "n": len(sub), "pearson_r": rp, "pearson_p": pp, "spearman_r": rs, "spearman_p": ps})
    return pd.DataFrame(rows)


def make_folds(n: int, k: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    return [np.asarray(f) for f in np.array_split(idx, k)]


def oof_r2_multitarget(X: np.ndarray, Y: np.ndarray, folds: list[np.ndarray]) -> dict:
    """OLS with intercept; OOF predictions for each column of Y. Returns metrics."""
    n, p = X.shape
    n_t = Y.shape[1]
    pred = np.full((n, n_t), np.nan)
    for te in folds:
        tr = np.setdiff1d(np.arange(n), te, assume_unique=False)
        Xtr = np.column_stack([np.ones(len(tr)), X[tr]])
        Xte = np.column_stack([np.ones(len(te)), X[te]])
        # solve for all targets at once
        beta, *_ = np.linalg.lstsq(Xtr, Y[tr], rcond=None)
        pred[te] = Xte @ beta
    r2s, rmses, srmses = [], [], []
    for j in range(n_t):
        y = Y[:, j]
        yhat = pred[:, j]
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
    # fold-wise mean R2 variability (average across targets of fold R2s)
    fold_means = []
    for te in folds:
        fr = []
        for j in range(n_t):
            y = Y[te, j]
            yhat = pred[te, j]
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
    """Spearman corr of upper-triangle RDMs. mode: z_euclidean | raw_euclidean | corr_distance."""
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
    elif mode == "corr_distance":
        # 1 - Pearson r across dimensions for each word pair via cosine of z-scored vectors ≈ corr
        def zrows(A):
            # standardize each word vector (across dims); undefined if zero variance
            mu = A.mean(axis=1, keepdims=True)
            sd = A.std(axis=1, keepdims=True)
            ok = sd.squeeze() > 0
            Z = np.zeros_like(A)
            Z[ok] = (A[ok] - mu[ok]) / sd[ok]
            # words with zero variance: leave zeros → corr_distance involving them set via pdist correlation
            return Z, ok

        Z1, ok1 = zrows(X_full)
        Z2, ok2 = zrows(X_sub)
        # Use correlation distance; pairs with zero-var words: pdist may yield nan — replace nan with 0.5 mid
        d1 = pdist(Z1, metric="correlation")
        d2 = pdist(Z2, metric="correlation")
        d1 = np.nan_to_num(d1, nan=0.5)
        d2 = np.nan_to_num(d2, nan=0.5)
    else:
        raise ValueError(mode)
    # Spearman via rank + pearson
    r1 = stats.rankdata(d1)
    r2 = stats.rankdata(d2)
    if r1.std() == 0 or r2.std() == 0:
        return float("nan")
    return float(np.corrcoef(r1, r2)[0, 1])


def all_combos(constrained: bool) -> list[tuple[str, ...]]:
    if constrained:
        out = []
        for s in itertools.combinations(SM_SENSORY, 2):
            for m in itertools.combinations(SM_MOTOR, 2):
                out.append(tuple(sorted(s + m, key=lambda d: SM_DIMS.index(d))))
        assert len(out) == 150
        return out
    out = list(itertools.combinations(SM_DIMS, 4))
    assert len(out) == 330
    return out


def evaluate_combos(train: pd.DataFrame, constrained: bool) -> pd.DataFrame:
    X_all = train[SM_DIMS].to_numpy(dtype=float)
    folds = make_folds(len(train), N_FOLDS, SEED_CV)
    combos = all_combos(constrained)
    rows = []
    for combo in combos:
        sel = list(combo)
        unsel = [d for d in SM_DIMS if d not in sel]
        Xi = train[sel].to_numpy(dtype=float)
        Yi = train[unsel].to_numpy(dtype=float)
        met = oof_r2_multitarget(Xi, Yi, folds)
        # RDM (primary z-euclidean); aux metrics for top later if needed — compute all three for completeness
        rdm_z = rdm_spearman(X_all, Xi, "z_euclidean")
        rdm_raw = rdm_spearman(X_all, Xi, "raw_euclidean")
        rdm_corr = rdm_spearman(X_all, Xi, "corr_distance")
        n_sens = sum(d in SM_SENSORY for d in sel)
        n_mot = sum(d in SM_MOTOR for d in sel)
        row = {
            "combo": "|".join(sel),
            "n_sensory": n_sens,
            "n_motor": n_mot,
            "constrained_s2m2": n_sens == 2 and n_mot == 2,
            "mean_cv_r2": met["mean_r2"],
            "min_cv_r2": met["min_r2"],
            "fold_mean_r2_sd": met["fold_mean_r2_sd"],
            "rdm_spearman_z_euclid": rdm_z,
            "rdm_spearman_raw_euclid": rdm_raw,
            "rdm_spearman_corr_dist": rdm_corr,
            "sel_mean_abs_corr": float(np.mean(np.abs(np.corrcoef(Xi.T)[np.triu_indices(4, 1)]))),
        }
        for j, d in enumerate(unsel):
            row[f"r2_{d}"] = met["r2_per_target"][j]
            row[f"rmse_{d}"] = met["rmse_per_target"][j]
            row[f"srmse_{d}"] = met["srmse_per_target"][j]
        for d in sel:
            row[f"selected_{d}"] = 1
        for d in unsel:
            row[f"selected_{d}"] = 0
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("mean_cv_r2", ascending=False).reset_index(drop=True)
    out["rank_cv_r2"] = np.arange(1, len(out) + 1)
    out["rank_rdm_z"] = out["rdm_spearman_z_euclid"].rank(ascending=False, method="min").astype(int)
    return out


def stability_analysis(train: pd.DataFrame, n_boot: int = N_BOOT) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bootstrap words; re-evaluate constrained 150 combos; track ranks and dim frequency."""
    combos = all_combos(True)
    combo_keys = ["|".join(c) for c in combos]
    ranks = {k: [] for k in combo_keys}
    dim_counts = {d: 0 for d in SM_DIMS}
    top1_scores = []
    rng = np.random.default_rng(SEED_STABILITY)
    n = len(train)
    for b in range(n_boot):
        # sample 80% without replacement
        ix = rng.choice(n, size=int(0.8 * n), replace=False)
        sub = train.iloc[ix].reset_index(drop=True)
        folds = make_folds(len(sub), N_FOLDS, SEED_CV + b)
        scores = []
        for combo in combos:
            sel = list(combo)
            unsel = [d for d in SM_DIMS if d not in sel]
            met = oof_r2_multitarget(sub[sel].to_numpy(float), sub[unsel].to_numpy(float), folds)
            scores.append(( "|".join(sel), met["mean_r2"], sel))
        scores.sort(key=lambda t: t[1], reverse=True)
        top1_scores.append(scores[0][1])
        for rank, (key, sc, sel) in enumerate(scores, start=1):
            ranks[key].append(rank)
            if rank <= 10:
                for d in sel:
                    dim_counts[d] += 1
        print(f"  stability bootstrap {b+1}/{n_boot}", flush=True)
    rank_rows = []
    for k, rs in ranks.items():
        rank_rows.append(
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
        )
    rank_df = pd.DataFrame(rank_rows).sort_values("mean_rank").reset_index(drop=True)
    # dim frequency among top-10 across bootstraps (max count = n_boot * 10 * ? no: each boot adds 10 combos * 4 dims)
    freq_df = pd.DataFrame(
        [{"dimension": d, "top10_count": dim_counts[d], "top10_rate": dim_counts[d] / (n_boot * 10)} for d in SM_DIMS]
    ).sort_values("top10_count", ascending=False)
    meta = {"n_boot": n_boot, "sample_frac": 0.8, "top1_mean_cv_r2_mean": float(np.mean(top1_scores)), "top1_mean_cv_r2_sd": float(np.std(top1_scores, ddof=1))}
    (TABLES / "stability_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return rank_df, freq_df


def scaling_compare(train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Compare scaling methods; fit on train only."""
    rows = []
    methods = ["winsor_minmax", "percentile"]
    for split_name, split in [("train", train), ("valid", valid), ("test", test)]:
        for c in CTRL_A + CTRL_B:
            x_tr = train[c].astype(float).to_numpy()
            x = split[c].astype(float).to_numpy()
            # log1p only for RT (positive, skewed); Zipf/Lg10CD already log-like
            use_log = c == "ldt_rt_elp"
            if use_log:
                x_tr_t = np.log1p(np.clip(x_tr, 0, None))
                x_t = np.log1p(np.clip(x, 0, None))
            else:
                x_tr_t, x_t = x_tr, x
            q01, q99 = np.percentile(x_tr_t, [1, 99])
            tr_sorted = np.sort(x_tr_t)

            def winsor_minmax(v):
                vw = np.clip(v, q01, q99)
                if q99 == q01:
                    return np.full_like(vw, 2.5)
                return 5.0 * (vw - q01) / (q99 - q01)

            def percentile(v):
                # train ecdf * 5
                r = np.searchsorted(tr_sorted, v, side="right") / len(tr_sorted)
                return 5.0 * r

            for method, fn in [("winsor01_99_minmax", winsor_minmax), ("percentile_ecdf", percentile)]:
                s = fn(x_t)
                s_r = np.round(s, 2)
                rows.append(
                    {
                        "split": split_name,
                        "indicator": c,
                        "method": method,
                        "log1p_before": use_log,
                        "n": len(s),
                        "raw_mean": float(np.mean(x)),
                        "raw_sd": float(np.std(x, ddof=1)),
                        "raw_skew": float(stats.skew(x, bias=False)),
                        "scaled_mean": float(np.mean(s)),
                        "scaled_sd": float(np.std(s, ddof=1)),
                        "scaled_skew": float(stats.skew(s, bias=False)),
                        "scaled_min": float(np.min(s)),
                        "scaled_max": float(np.max(s)),
                        "pct_at_0": float(np.mean(s_r <= 0)),
                        "pct_at_5": float(np.mean(s_r >= 5)),
                        "n_unique_rounded": int(len(np.unique(s_r))),
                        "round_info_loss_mae": float(np.mean(np.abs(s - s_r))),
                    }
                )
    # SM reference on train for comparison
    for d in SM_DIMS:
        x = train[d].astype(float).to_numpy()
        rows.append(
            {
                "split": "train",
                "indicator": d,
                "method": "sensorimotor_raw_0_5",
                "log1p_before": False,
                "n": len(x),
                "raw_mean": float(np.mean(x)),
                "raw_sd": float(np.std(x, ddof=1)),
                "raw_skew": float(stats.skew(x, bias=False)),
                "scaled_mean": float(np.mean(x)),
                "scaled_sd": float(np.std(x, ddof=1)),
                "scaled_skew": float(stats.skew(x, bias=False)),
                "scaled_min": float(np.min(x)),
                "scaled_max": float(np.max(x)),
                "pct_at_0": float(np.mean(np.round(x, 2) <= 0)),
                "pct_at_5": float(np.mean(np.round(x, 2) >= 5)),
                "n_unique_rounded": int(len(np.unique(np.round(x, 2)))),
                "round_info_loss_mae": float(np.mean(np.abs(x - np.round(x, 2)))),
            }
        )
    return pd.DataFrame(rows)


def apply_winsor_minmax_train(train: pd.DataFrame, df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    params = {}
    for c in cols:
        x_tr = train[c].astype(float).to_numpy()
        use_log = c == "ldt_rt_elp"
        x_tr_t = np.log1p(np.clip(x_tr, 0, None)) if use_log else x_tr
        q01, q99 = np.percentile(x_tr_t, [1, 99])
        params[c] = {"q01": float(q01), "q99": float(q99), "log1p": use_log}

        def transform(v, q01=q01, q99=q99, use_log=use_log):
            vt = np.log1p(np.clip(v, 0, None)) if use_log else v
            vw = np.clip(vt, q01, q99)
            if q99 == q01:
                return 2.5
            return float(5.0 * (vw - q01) / (q99 - q01))

        out[f"{c}_scaled"] = out[c].astype(float).map(transform)
        out[f"{c}_target"] = out[f"{c}_scaled"].map(lambda x: f"{x:.2f}")
    (PROC / "scaling_params_train.json").write_text(json.dumps(params, indent=2) + "\n")
    return out


def write_prompts():
    """Write provisional prompt templates (not final)."""
    sm11 = """Please rate the extent to which the concept represented by the following word is experienced through each of the sensory and motor dimensions listed below.

Word

{word}

Rating scale

0 = Not at all
5 = Greatly

Sensory dimensions (to what extent do you experience this concept by each of the following senses?)

- Auditory: By hearing
- Gustatory: By tasting
- Haptic: By feeling through touch
- Interoceptive: By sensations inside your body
- Olfactory: By smelling
- Visual: By seeing

Motor dimensions (to what extent do you experience this concept by performing an action with each of the following parts of the body?)

- Foot_leg: Foot / leg
- Hand_arm: Hand / arm
- Head: Head excluding mouth
- Mouth: Mouth / throat
- Torso: Torso

Provide a rating between 0 and 5 for each dimension, rounded to two decimal places.

The output should be in the format "Dimension: Rating", with one dimension per line. Please do not output anything else."""

    sm4_template = """Please rate the extent to which the concept represented by the following word is experienced through each of the sensory and motor dimensions listed below.

Word

{word}

Rating scale

0 = Not at all
5 = Greatly

{dimension_block}

Provide a rating between 0 and 5 for each dimension, rounded to two decimal places.

The output should be in the format "Dimension: Rating", with one dimension per line. Please do not output anything else."""

    ctrl_a = """Please provide psycholinguistic estimates for the following English word on each dimension listed below.

Word

{word}

These values are rescaled ratings on a 0–5 scale (not the original measurement units). Higher values mean:
- AoA: later age of acquisition
- Prevalence: known by more people
- LDT_RT: slower lexical decision
- LDT_ACC: higher lexical decision accuracy

Rating scale

0 = Minimum (after rescaling)
5 = Maximum (after rescaling)

Dimensions

- AoA: Rescaled age of acquisition
- Prevalence: Rescaled word prevalence
- LDT_RT: Rescaled lexical decision reaction time
- LDT_ACC: Rescaled lexical decision accuracy

Provide a value between 0 and 5 for each dimension, rounded to two decimal places.

The output should be in the format "Dimension: Rating", with one dimension per line. Please do not output anything else."""

    ctrl_b = """Please provide form and corpus-statistic estimates for the following English word on each dimension listed below.

Word

{word}

These values are rescaled ratings on a 0–5 scale (not the original measurement units). Higher values mean:
- Zipf: higher subtitle frequency
- Lg10CD: higher contextual diversity
- NLett: longer orthographic length
- OLD20: greater orthographic distance to neighbors (less dense neighborhood)

Rating scale

0 = Minimum (after rescaling)
5 = Maximum (after rescaling)

Dimensions

- Zipf: Rescaled Zipf frequency (SUBTLEX-US)
- Lg10CD: Rescaled log contextual diversity (SUBTLEX-US)
- NLett: Rescaled letter length
- OLD20: Rescaled OLD20

Provide a value between 0 and 5 for each dimension, rounded to two decimal places.

The output should be in the format "Dimension: Rating", with one dimension per line. Please do not output anything else."""

    (PROMPTS / "sensorimotor_full_v1.txt").write_text(sm11 + "\n")
    (PROMPTS / "sensorimotor_reduced_PLACEHOLDER.txt").write_text(
        sm4_template
        + "\n\n# NOTE: {dimension_block} will be filled after researchers select the final 4 dimensions.\n"
        + "# Placeholder example uses Visual, Haptic, Hand_arm, Mouth.\n"
    )
    # concrete placeholder for token counting
    example_block = """Sensory dimensions

- Visual: By seeing
- Haptic: By feeling through touch

Motor dimensions

- Hand_arm: Hand / arm
- Mouth: Mouth / throat"""
    (PROMPTS / "sensorimotor_reduced_example_VHHaMo.txt").write_text(
        sm4_template.replace("{dimension_block}", example_block) + "\n"
    )
    (PROMPTS / "control_a_v1.txt").write_text(ctrl_a + "\n")
    (PROMPTS / "control_b_v1.txt").write_text(ctrl_b + "\n")


def format_answer(dims: list[str], values: dict[str, str]) -> str:
    return "\n".join(f"{d}: {values[d]}" for d in dims)


def token_audit(train: pd.DataFrame, top_combo: list[str] | None):
    """Measure tokens with Gemma tokenizer (HF AutoTokenizer; no Metal needed)."""
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from common import load_experiment_config, resolve_model_path, user_messages
    from transformers import AutoTokenizer

    cfg = load_experiment_config(str(ROOT / "configs/experiment.yaml"))
    model_path = str(resolve_model_path(cfg["model"]["repo_id"], cfg["model"]["revision"]))
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

    def _len_ids(out):
        if hasattr(out, "input_ids"):
            return len(out.input_ids)
        if isinstance(out, dict) and "input_ids" in out:
            return len(out["input_ids"])
        return len(out)

    sm11_prompt = (PROMPTS / "sensorimotor_full_v1.txt").read_text()
    sm4_prompt = (PROMPTS / "sensorimotor_reduced_example_VHHaMo.txt").read_text()
    ca_prompt = (PROMPTS / "control_a_v1.txt").read_text()
    cb_prompt = (PROMPTS / "control_b_v1.txt").read_text()

    # sample words for variability
    words = train["word"].head(50).tolist()
    # answers: use rounded train means as dummy content for length (structure matters)
    sm11_ans = format_answer(SM_DIMS, {d: "1.23" for d in SM_DIMS})
    sm4_dims = top_combo if top_combo else ["Visual", "Haptic", "Hand_arm", "Mouth"]
    # rebuild sm4 prompt with actual top combo labels if available
    labels = {
        "Auditory": "By hearing",
        "Gustatory": "By tasting",
        "Haptic": "By feeling through touch",
        "Interoceptive": "By sensations inside your body",
        "Olfactory": "By smelling",
        "Visual": "By seeing",
        "Foot_leg": "Foot / leg",
        "Hand_arm": "Hand / arm",
        "Head": "Head excluding mouth",
        "Mouth": "Mouth / throat",
        "Torso": "Torso",
    }
    sens = [d for d in sm4_dims if d in SM_SENSORY]
    mot = [d for d in sm4_dims if d in SM_MOTOR]
    block = "Sensory dimensions\n\n" + "\n".join(f"- {d}: {labels[d]}" for d in sens)
    block += "\n\nMotor dimensions\n\n" + "\n".join(f"- {d}: {labels[d]}" for d in mot)
    sm4_template = (PROMPTS / "sensorimotor_reduced_PLACEHOLDER.txt").read_text().split("# NOTE")[0]
    sm4_prompt = sm4_template.replace("{dimension_block}", block)
    (PROMPTS / "sensorimotor_reduced_from_top_cv.txt").write_text(sm4_prompt)

    sm4_ans = format_answer(sm4_dims, {d: "1.23" for d in sm4_dims})
    ca_dims = ["AoA", "Prevalence", "LDT_RT", "LDT_ACC"]
    cb_dims = ["Zipf", "Lg10CD", "NLett", "OLD20"]
    ca_ans = format_answer(ca_dims, {d: "1.23" for d in ca_dims})
    cb_ans = format_answer(cb_dims, {d: "1.23" for d in cb_dims})

    def count_for(prompt_tmpl: str, answer: str, word: str):
        prompt = prompt_tmpl.replace("{word}", word)
        messages = user_messages(prompt) + [{"role": "assistant", "content": answer}]
        # Match mlx_lm ChatDataset: prompt mask uses add_generation_prompt=True
        prompt_ids = tokenizer.apply_chat_template(
            messages[:-1], tokenize=True, add_generation_prompt=True
        )
        full_ids = tokenizer.apply_chat_template(messages, tokenize=True)
        n_prompt = _len_ids(prompt_ids)
        n_full = _len_ids(full_ids)
        n_answer = n_full - n_prompt  # loss tokens if mask_prompt
        return n_prompt, n_answer, n_full

    rows = []
    conditions = [
        ("sensorimotor_full_11", sm11_prompt, sm11_ans),
        ("sensorimotor_reduced_4", sm4_prompt, sm4_ans),
        ("control_a_4", ca_prompt, ca_ans),
        ("control_b_4", cb_prompt, cb_ans),
    ]
    for cond, tmpl, ans in conditions:
        vals = [count_for(tmpl, ans, w) for w in words]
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
                "note": "answer uses fixed '1.23' placeholders; mask_prompt loss ≈ answer segment",
            }
        )
    return pd.DataFrame(rows)


def save_fig(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_figures(res150: pd.DataFrame, res330: pd.DataFrame, freq_df: pd.DataFrame, scaling: pd.DataFrame, tokens: pd.DataFrame, train: pd.DataFrame):
    # 1. Rank plot mean CV R2 (150)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(res150["rank_cv_r2"], res150["mean_cv_r2"], color="#4C78A8", lw=1)
    ax.set_xlabel("Rank (by mean CV R²)")
    ax.set_ylabel("Mean CV R² (unselected 7 dims)")
    ax.set_title("Constrained S2+M2 combinations (n=150)")
    save_fig(fig, FIGS / "dim_selection/rank_mean_cv_r2_s2m2")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(res330["rank_cv_r2"], res330["mean_cv_r2"], color="#F58518", lw=1)
    ax.set_xlabel("Rank (by mean CV R²)")
    ax.set_ylabel("Mean CV R² (unselected 7 dims)")
    ax.set_title("Unconstrained 4-dim combinations (n=330)")
    save_fig(fig, FIGS / "dim_selection/rank_mean_cv_r2_all330")

    # 2. Scatter CV vs RDM
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(res150["mean_cv_r2"], res150["rdm_spearman_z_euclid"], s=18, alpha=0.7, c="#4C78A8", label="S2+M2")
    ax.set_xlabel("Mean CV R²")
    ax.set_ylabel("RDM Spearman (z-Euclidean)")
    ax.set_title("Prediction vs RDM preservation (constrained)")
    save_fig(fig, FIGS / "dim_selection/scatter_cv_r2_vs_rdm_s2m2")

    # 3. Top combo per-unselected-dim R2
    top = res150.iloc[0]
    unsel = [d for d in SM_DIMS if top[f"selected_{d}"] == 0]
    fig, ax = plt.subplots(figsize=(8, 4))
    vals = [top[f"r2_{d}"] for d in unsel]
    ax.bar(unsel, vals, color="#54A24B")
    ax.axhline(top["mean_cv_r2"], color="black", ls="--", lw=1, label="mean")
    ax.set_ylabel("CV R²")
    ax.set_title(f"Top combo OOF R² by unselected dim\n{top['combo']}")
    ax.tick_params(axis="x", rotation=40)
    ax.legend()
    save_fig(fig, FIGS / "dim_selection/top_combo_unselected_r2")

    # 4. Dimension selection frequency
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(freq_df["dimension"], freq_df["top10_rate"], color="#E45756")
    ax.set_ylabel("Rate in bootstrap top-10 combos")
    ax.set_title("Dimension selection frequency (stability)")
    ax.tick_params(axis="x", rotation=40)
    save_fig(fig, FIGS / "dim_selection/dimension_selection_frequency")

    # 5. Scaling distributions vs SM
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    sm_pool = train[SM_DIMS].astype(float).values.ravel()
    axes[0, 0].hist(sm_pool, bins=40, color="#4C78A8", alpha=0.8)
    axes[0, 0].set_title("Sensorimotor (all 11, train)")
    # control A scaled
    sc = scaling[(scaling.split == "train") & (scaling.method == "winsor01_99_minmax") & (scaling.indicator.isin(CTRL_A))]
    # recompute a quick scaled example for hist - use aoa from train already in scaling table means only; plot raw for simplicity
    for ax, cols, title in [
        (axes[0, 1], CTRL_A, "Control A raw (train)"),
        (axes[1, 0], CTRL_B, "Control B raw (train)"),
    ]:
        vals = np.concatenate([train[c].astype(float).to_numpy() for c in cols])
        ax.hist(vals, bins=40, color="#F58518", alpha=0.8)
        ax.set_title(title)
    # scaled A using params
    from json import loads

    params = loads((PROC / "scaling_params_train.json").read_text()) if (PROC / "scaling_params_train.json").exists() else {}
    axes[1, 1].hist(sm_pool, bins=40, color="#4C78A8", alpha=0.35, label="SM")
    # overlay one scaled indicator if params exist
    if params:
        c = "aoa_kuperman"
        p = params[c]
        x = train[c].astype(float).to_numpy()
        xt = np.log1p(np.clip(x, 0, None)) if p["log1p"] else x
        s = 5.0 * (np.clip(xt, p["q01"], p["q99"]) - p["q01"]) / (p["q99"] - p["q01"] + 1e-12)
        axes[1, 1].hist(s, bins=40, color="#E45756", alpha=0.55, label="AoA scaled")
        axes[1, 1].legend(fontsize=8)
    axes[1, 1].set_title("SM vs example scaled Control A")
    fig.suptitle("Distribution comparison (raw / scaled)")
    save_fig(fig, FIGS / "scaling/distribution_comparison")

    # 6. Token comparison
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(tokens["condition"], tokens["total_tokens_mean"], yerr=tokens["total_tokens_sd"], color="#72B7B2", capsize=3)
    ax.set_ylabel("Total tokens (mean ± SD)")
    ax.set_title("Token counts by provisional condition")
    ax.tick_params(axis="x", rotation=25)
    save_fig(fig, FIGS / "tokens/token_totals_by_condition")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(tokens["condition"], tokens["answer_loss_tokens_mean"], yerr=tokens["answer_loss_tokens_sd"], color="#B279A2", capsize=3)
    ax.set_ylabel("Answer / loss tokens (mean ± SD)")
    ax.set_title("Loss-segment tokens (mask_prompt ≈ answer)")
    ax.tick_params(axis="x", rotation=25)
    save_fig(fig, FIGS / "tokens/loss_tokens_by_condition")


def main():
    for d in [PROC / "splits", TABLES, FIGS / "dim_selection", FIGS / "scaling", FIGS / "tokens", FIGS / "control_ab", PROMPTS]:
        d.mkdir(parents=True, exist_ok=True)

    print("Loading Phase 1A matched table...", flush=True)
    df = load_matched()
    special = audit_special_words(df)
    special.to_csv(TABLES / "special_words_audit.csv", index=False)

    print("Building common complete pool...", flush=True)
    pool, excl_log = build_common_pool(df)
    excl_log.to_csv(TABLES / "exclusion_cascade.csv", index=False)
    pool_path = PROC / "common_complete_words.csv"
    keep_cols = ["word", "key", "exclusion_reason"] + SM_DIMS + CTRL_A + CTRL_B
    pool[keep_cols].to_csv(pool_path, index=False)

    eligible = df[df["eligible_bool"]].copy()
    bias = describe_bias(pool, eligible)
    bias.to_csv(TABLES / "common_vs_eligible_bias.csv", index=False)

    print(f"Common complete words: {len(pool)} / eligible {len(eligible)} ({100*len(pool)/len(eligible):.1f}%)", flush=True)

    splits = make_splits(pool, SEED_SPLIT)
    for name, tab in splits.items():
        tab[keep_cols].to_csv(PROC / "splits" / f"{name}.csv", index=False)
    split_meta = {
        "seed": SEED_SPLIT,
        "method": "numpy.random.default_rng(seed).permutation over common complete words sorted by word",
        "n_common": len(pool),
        "n_train": N_TRAIN,
        "n_valid": N_VALID,
        "n_test": N_TEST,
        "created_at_utc": utc_now(),
    }
    (PROC / "splits/split_meta.json").write_text(json.dumps(split_meta, indent=2) + "\n")
    train, valid, test = splits["train"], splits["valid"], splits["test"]

    print("Control A/B redundancy...", flush=True)
    red = control_ab_redundancy(train)
    red.to_csv(TABLES / "control_ab_pairwise_corr_train.csv", index=False)
    # focus pairs
    focus = [
        ("ldt_rt_elp", "ldt_acc_elp"),
        ("zipf_subtlex", "lg10cd_subtlex"),
        ("nlett", "old20"),
        ("aoa_kuperman", "prevalence_brys"),
    ]
    focus_rows = []
    for a, b in focus:
        sub = red[(red.a == a) & (red.b == b) | (red.a == b) & (red.b == a)]
        if len(sub):
            focus_rows.append(sub.iloc[0].to_dict())
    pd.DataFrame(focus_rows).to_csv(TABLES / "control_ab_focus_redundancy.csv", index=False)

    # descriptives on common/train
    desc_rows = []
    for c in CTRL_A + CTRL_B + SM_DIMS:
        x = train[c].astype(float)
        desc_rows.append(
            {
                "indicator": c,
                "n": int(x.notna().sum()),
                "missing_rate": float(x.isna().mean()),
                "mean": float(x.mean()),
                "sd": float(x.std(ddof=1)),
                "median": float(x.median()),
                "skew": float(stats.skew(x, bias=False)),
                "min": float(x.min()),
                "max": float(x.max()),
                "pct_zero": float((x == 0).mean()) if c in SM_DIMS else np.nan,
                "n_unique": int(x.nunique()),
            }
        )
    pd.DataFrame(desc_rows).to_csv(TABLES / "descriptives_train_common.csv", index=False)

    print("Evaluating constrained 150 combinations...", flush=True)
    res150 = evaluate_combos(train, constrained=True)
    res150.to_csv(TABLES / "dim_combo_results_s2m2.csv", index=False)
    print("Evaluating unconstrained 330 combinations...", flush=True)
    res330 = evaluate_combos(train, constrained=False)
    res330.to_csv(TABLES / "dim_combo_results_all330.csv", index=False)

    # top10 tables
    res150.head(10).to_csv(TABLES / "top10_cv_r2_s2m2.csv", index=False)
    res150.sort_values("rdm_spearman_z_euclid", ascending=False).head(10).to_csv(TABLES / "top10_rdm_s2m2.csv", index=False)
    res330.head(10).to_csv(TABLES / "top10_cv_r2_all330.csv", index=False)

    print("Stability analysis (20 bootstraps × 150)...", flush=True)
    rank_df, freq_df = stability_analysis(train, N_BOOT)
    rank_df.to_csv(TABLES / "stability_combo_ranks_s2m2.csv", index=False)
    freq_df.to_csv(TABLES / "stability_dimension_frequency.csv", index=False)

    print("Scaling comparison...", flush=True)
    scaling = scaling_compare(train, valid, test)
    scaling.to_csv(TABLES / "scaling_comparison.csv", index=False)
    # apply recommended scaling to train for distribution figs / optional preview (not final dataset)
    _ = apply_winsor_minmax_train(train, train, CTRL_A + CTRL_B)

    print("Writing prompts...", flush=True)
    write_prompts()

    top_combo = res150.iloc[0]["combo"].split("|")
    print("Token audit (requires local model cache)...", flush=True)
    try:
        tokens = token_audit(train, top_combo)
        tokens.to_csv(TABLES / "token_counts_by_condition.csv", index=False)
    except Exception as e:
        warnings.warn(f"Token audit failed: {e}")
        tokens = pd.DataFrame(
            [
                {"condition": "sensorimotor_full_11", "total_tokens_mean": np.nan, "total_tokens_sd": np.nan, "answer_loss_tokens_mean": np.nan, "answer_loss_tokens_sd": np.nan},
                {"condition": "sensorimotor_reduced_4", "total_tokens_mean": np.nan, "total_tokens_sd": np.nan, "answer_loss_tokens_mean": np.nan, "answer_loss_tokens_sd": np.nan},
                {"condition": "control_a_4", "total_tokens_mean": np.nan, "total_tokens_sd": np.nan, "answer_loss_tokens_mean": np.nan, "answer_loss_tokens_sd": np.nan},
                {"condition": "control_b_4", "total_tokens_mean": np.nan, "total_tokens_sd": np.nan, "answer_loss_tokens_mean": np.nan, "answer_loss_tokens_sd": np.nan},
            ]
        )
        tokens.to_csv(TABLES / "token_counts_by_condition.csv", index=False)

    print("Figures...", flush=True)
    make_figures(res150, res330, freq_df, scaling, tokens, train)

    # Correlation heatmap Control A/B
    fig, ax = plt.subplots(figsize=(6, 5))
    cols = CTRL_A + CTRL_B
    mat = train[cols].corr()
    im = ax.imshow(mat, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    labels = [CTRL_A_LABELS.get(c, CTRL_B_LABELS.get(c, c)) for c in cols]
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title("Control A/B correlations (train)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    save_fig(fig, FIGS / "control_ab/corr_heatmap_train")

    summary = {
        "created_at_utc": utc_now(),
        "seed_split": SEED_SPLIT,
        "seed_cv": SEED_CV,
        "seed_stability": SEED_STABILITY,
        "n_lancaster": int(len(df)),
        "n_eligible": int(len(eligible)),
        "n_common_complete": int(len(pool)),
        "pct_common_of_eligible": float(len(pool) / len(eligible)),
        "splits": {"train": N_TRAIN, "valid": N_VALID, "test": N_TEST},
        "control_a": CTRL_A,
        "control_b": CTRL_B,
        "top_s2m2_by_cv_r2": res150.head(5)[["combo", "mean_cv_r2", "min_cv_r2", "rdm_spearman_z_euclid"]].to_dict("records"),
        "top_s2m2_by_rdm": res150.sort_values("rdm_spearman_z_euclid", ascending=False)
        .head(5)[["combo", "mean_cv_r2", "rdm_spearman_z_euclid"]]
        .to_dict("records"),
        "top_all330_by_cv_r2": res330.head(5)[["combo", "mean_cv_r2", "n_sensory", "n_motor", "rdm_spearman_z_euclid"]].to_dict("records"),
        "focus_redundancy": focus_rows,
        "software": {"numpy": np.__version__, "pandas": pd.__version__},
    }
    (PROC / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Done.", json.dumps({k: summary[k] for k in ["n_common_complete", "pct_common_of_eligible", "top_s2m2_by_cv_r2"]}, indent=2))


if __name__ == "__main__":
    main()
