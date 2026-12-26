#!/usr/bin/env python3
"""Phase 1A feasibility analysis for non-sensorimotor control datasets.

Reads existing Lancaster splits (never overwrites them) and candidate
psycholinguistic / form databases under phase1a/raw/. Writes tables, figures,
and matched data under phase1a/{processed,tables,figures}/.

Usage (from repo root):
  MPLCONFIGDIR=/tmp/mpl .venv/bin/python phase1a/scripts/run_phase1a_analysis.py
"""

from __future__ import annotations

import json
import math
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
P1A = ROOT / "phase1a"
RAW = P1A / "raw"
PROC = P1A / "processed"
TABLES = P1A / "tables"
FIGS = P1A / "figures"

# Lancaster 11 sensorimotor dimensions (same order as configs/experiment.yaml)
SM_DIMS = [
    "Auditory",
    "Gustatory",
    "Haptic",
    "Interoceptive",
    "Olfactory",
    "Visual",
    "Foot_leg",
    "Hand_arm",
    "Head",
    "Mouth",
    "Torso",
]

# Candidate indicators for Control A / B (plus auxiliary excluded-from-training vars)
INDICATORS = {
    # Control A (psycholinguistic / lexical knowledge & processing)
    "aoa_kuperman": {
        "label": "AoA (Kuperman)",
        "control": "A",
        "source": "kuperman_original",
        "unit": "years (retrospective rating)",
        "scale_raw": "continuous ~1–25",
    },
    "prevalence_brys": {
        "label": "Word prevalence (Brysbaert)",
        "control": "A",
        "source": "brysbaert_original",
        "unit": "probit / z of % known",
        "scale_raw": "approx -2.58–2.58",
    },
    "fam_glasgow": {
        "label": "Familiarity (Glasgow)",
        "control": "A",
        "source": "glasgow_original",
        "unit": "1–7 rating",
        "scale_raw": "1–7",
    },
    "ldt_rt_elp": {
        "label": "LDT RT (ELP via SCOPE)",
        "control": "A",
        "source": "scope_elp",
        "unit": "ms",
        "scale_raw": "positive continuous",
    },
    "ldt_acc_elp": {
        "label": "LDT accuracy (ELP via SCOPE)",
        "control": "A",
        "source": "scope_elp",
        "unit": "proportion correct",
        "scale_raw": "0–1",
    },
    # Control B (form / corpus statistics)
    "zipf_subtlex": {
        "label": "Zipf frequency (SUBTLEX-US)",
        "control": "B",
        "source": "subtlex_original",
        "unit": "Zipf (log10 freq scale)",
        "scale_raw": "~1–7",
    },
    "lg10wf_subtlex": {
        "label": "Lg10WF (SUBTLEX-US)",
        "control": "B",
        "source": "subtlex_original",
        "unit": "log10(count+1)",
        "scale_raw": "continuous",
    },
    "lg10cd_subtlex": {
        "label": "Lg10CD / contextual diversity (SUBTLEX-US)",
        "control": "B",
        "source": "subtlex_original",
        "unit": "log10(film count+1)",
        "scale_raw": "continuous",
    },
    "subtlcd_pct": {
        "label": "SUBTLCD % films (SUBTLEX-US)",
        "control": "B",
        "source": "subtlex_original",
        "unit": "% of films",
        "scale_raw": "0–100",
    },
    "orth_n": {
        "label": "Orthographic N (ELP via SCOPE)",
        "control": "B",
        "source": "scope_elp",
        "unit": "count of 1-letter neighbors",
        "scale_raw": "non-negative integer",
    },
    "old20": {
        "label": "OLD20 (ELP via SCOPE)",
        "control": "B",
        "source": "scope_elp",
        "unit": "mean Levenshtein distance",
        "scale_raw": "positive continuous",
    },
    "nlett": {
        "label": "Letter length",
        "control": "B",
        "source": "derived_lancaster",
        "unit": "characters (no spaces)",
        "scale_raw": "positive integer",
    },
    "nmorph": {
        "label": "N morphemes (ELP via SCOPE)",
        "control": "B",
        "source": "scope_elp",
        "unit": "count",
        "scale_raw": "positive integer",
    },
    "nphon": {
        "label": "N phonemes (ELP via SCOPE)",
        "control": "B",
        "source": "scope_elp",
        "unit": "count",
        "scale_raw": "positive integer",
    },
    "nsyll": {
        "label": "N syllables (ELP via SCOPE)",
        "control": "B",
        "source": "scope_elp",
        "unit": "count",
        "scale_raw": "positive integer",
    },
    "phon_n": {
        "label": "Phonological N (ELP via SCOPE)",
        "control": "B",
        "source": "scope_elp",
        "unit": "count of 1-phoneme neighbors",
        "scale_raw": "non-negative integer",
    },
    # Auxiliary (excluded from control training targets; used only for association checks)
    "concreteness_brys_scope": {
        "label": "Concreteness (Brysbaert via SCOPE; AUX)",
        "control": "AUX",
        "source": "scope_aux",
        "unit": "1–5 rating",
        "scale_raw": "1–5",
    },
}

CANDIDATE_COLS = [k for k, v in INDICATORS.items() if v["control"] in ("A", "B")]
AUX_COLS = [k for k, v in INDICATORS.items() if v["control"] == "AUX"]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def casefold_key(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.casefold()


def to_float(series: pd.Series) -> pd.Series:
    """Parse numeric strings; treat '', 'NA', 'NaN', 'None' as missing. Do not invent values."""
    s = series.astype(str).str.strip()
    s = s.replace({"": np.nan, "NA": np.nan, "NaN": np.nan, "nan": np.nan, "None": np.nan, "NONE": np.nan})
    return pd.to_numeric(s, errors="coerce")


def load_lancaster() -> pd.DataFrame:
    path = ROOT / "data/raw/lancaster_sensorimotor_norms/Lancaster_sensorimotor_norms_for_39707_words.csv"
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
    df = pd.DataFrame({"word": raw["Word"].str.strip(), "word_raw": raw["Word"]})
    df["key"] = casefold_key(df["word"])
    assert df["key"].is_unique
    for d in SM_DIMS:
        col = f"{d}.mean"
        df[d] = raw[col].astype(float)
    df["list_perceptual"] = raw["List#.perceptual"]
    df["list_action"] = raw["List#.action"]
    df["nlett"] = df["word"].str.replace(" ", "", regex=False).str.len().astype(float)
    df["has_space"] = df["word"].str.contains(" ")
    df["has_hyphen"] = df["word"].str.contains("-")
    return df


def apply_existing_exclusions(df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce exclusion logic from scripts/prepare_data.py (read-only)."""
    import yaml

    cfg = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
    reasons = pd.Series("", index=df.index)
    detail = pd.Series("", index=df.index)

    def mark(mask, reason, det=""):
        m = mask & (reasons == "")
        reasons[m] = reason
        detail[m] = det if isinstance(det, str) else det[m]

    wat_targets = {w.casefold() for w in cfg["wat"]["target_words"]}
    family = pd.read_csv(
        ROOT / cfg["exclusions"]["wat_word_family_csv"], dtype=str, keep_default_na=False
    )
    family_excl = family[family.decision == "exclude"]
    fam_map = dict(
        zip(
            family_excl.word.str.casefold(),
            family_excl.relation + " of " + family_excl.target,
        )
    )
    mark(df.key.isin(wat_targets), "wat_target", "WAT target word")
    mark(
        df.key.isin(fam_map) & ~df.key.isin(wat_targets),
        "wat_word_family",
        df.key.map(fam_map).fillna(""),
    )
    cal = cfg["exclusions"]["calibrator_control_words"]
    cal_map = {w.casefold(): role for role, ws in cal.items() for w in ws}
    mark(df.key.isin(cal_map), "calibrator_or_control", df.key.map(cal_map).fillna(""))
    if cfg["exclusions"]["exclude_unverifiable_list_ids"]:
        na_both = df.list_perceptual.str.endswith("_NA") & df.list_action.str.endswith("_NA")
        mark(na_both, "unverifiable_list_id", "both list IDs *_NA")
    if cfg["exclusions"]["exclude_multiword"]:
        mark(df.word.str.contains(" "), "multiword", "contains a space")

    out = df.copy()
    out["exclusion_reason"] = reasons
    out["exclusion_detail"] = detail
    out["eligible"] = out["exclusion_reason"] == ""
    return out


def load_splits() -> dict[str, set[str]]:
    splits = {}
    for name in ("train", "valid", "test"):
        t = pd.read_csv(
            ROOT / f"data/processed/splits/{name}.csv",
            dtype=str,
            keep_default_na=False,
            na_filter=False,
        )
        splits[name] = set(casefold_key(t["word"]))
    seen = Path(PROC / "train_words_seen_by_it200.txt").read_text().splitlines()
    splits["train_seen_it200"] = {w.casefold() for w in seen if w}
    assert len(splits["train"]) == 2000
    assert len(splits["valid"]) == 200
    assert len(splits["test"]) == 200
    assert len(splits["train_seen_it200"]) == 800
    return splits


def load_kuperman() -> pd.DataFrame:
    path = RAW / "kuperman_aoa/AoA_ratings_Kuperman_et_al_BRM_with_PoS.xlsx"
    df = pd.read_excel(path, sheet_name="Sheet1", dtype=str)
    df = df.rename(columns={"Word": "src_word", "Rating.Mean": "aoa_kuperman"})
    df["key"] = casefold_key(df["src_word"])
    # Keep first occurrence if any duplicate keys (should be unique)
    n_dup = df["key"].duplicated().sum()
    if n_dup:
        warnings.warn(f"Kuperman duplicate keys: {n_dup}; keeping first")
        df = df.drop_duplicates("key", keep="first")
    df["aoa_kuperman"] = to_float(df["aoa_kuperman"])
    return df[["key", "src_word", "aoa_kuperman"]]


def load_prevalence() -> pd.DataFrame:
    path = RAW / "brysbaert_prevalence/English_Word_Prevalences.xlsx"
    df = pd.read_excel(path, sheet_name="Prevalence", dtype=str)
    df = df.rename(columns={"Word": "src_word", "Prevalence": "prevalence_brys"})
    df["key"] = casefold_key(df["src_word"])
    n_dup = df["key"].duplicated().sum()
    if n_dup:
        warnings.warn(f"Prevalence duplicate keys: {n_dup}; keeping first")
        df = df.drop_duplicates("key", keep="first")
    df["prevalence_brys"] = to_float(df["prevalence_brys"])
    return df[["key", "src_word", "prevalence_brys"]]


def load_subtlex() -> pd.DataFrame:
    path = RAW / "subtlex_us/SUBTLEX_US_PoS_Zipf.xlsx"
    df = pd.read_excel(path, sheet_name=0, dtype=str)
    df = df.rename(
        columns={
            "Word": "src_word",
            "Zipf-value": "zipf_subtlex",
            "Lg10WF": "lg10wf_subtlex",
            "Lg10CD": "lg10cd_subtlex",
            "SUBTLCD": "subtlcd_pct",
        }
    )
    df["key"] = casefold_key(df["src_word"])
    n_dup = df["key"].duplicated().sum()
    if n_dup:
        warnings.warn(f"SUBTLEX duplicate keys: {n_dup}; keeping first")
        df = df.drop_duplicates("key", keep="first")
    for c in ("zipf_subtlex", "lg10wf_subtlex", "lg10cd_subtlex", "subtlcd_pct"):
        df[c] = to_float(df[c])
    return df[["key", "src_word", "zipf_subtlex", "lg10wf_subtlex", "lg10cd_subtlex", "subtlcd_pct"]]


def load_glasgow() -> pd.DataFrame:
    """Use JASP-library Glasgow CSV (same M/SD/N layout as Scott et al. ESM).

    Springer ESM (Glasgow_Norms_ESM.csv) uses a two-row header; the cleaned
    single-header CSV from the JASP data library is used for analysis. Bare
    words only (rows with parentheses = sense glosses are excluded).
    """
    path = RAW / "glasgow_norms/Glasgow_Norms.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
    df = df.rename(columns={"word": "src_word", "M FAM": "fam_glasgow"})
    # Exclude disambiguated forms with parentheses (different senses)
    bare = ~df["src_word"].str.contains(r"[\(\)]", regex=True)
    df = df.loc[bare].copy()
    df["key"] = casefold_key(df["src_word"])
    n_dup = df["key"].duplicated().sum()
    if n_dup:
        # Ambiguous bare forms may still duplicate after removing glossed rows; keep first
        warnings.warn(f"Glasgow bare-word duplicate keys: {n_dup}; keeping first")
        df = df.drop_duplicates("key", keep="first")
    df["fam_glasgow"] = to_float(df["fam_glasgow"])
    return df[["key", "src_word", "fam_glasgow"]]

def load_scope_elp() -> pd.DataFrame:
    path = RAW / "scope/scope_lancaster_query.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
    df = df.rename(
        columns={
            "Word": "src_word",
            "OLD20": "old20",
            "Orth_N": "orth_n",
            "NPhon": "nphon",
            "NSyll": "nsyll",
            "NMorph": "nmorph",
            "Phon_N": "phon_n",
            "LexicalD_RT_V_ELP": "ldt_rt_elp",
            "LexicalD_ACC_V_ELP": "ldt_acc_elp",
            "NLett": "nlett_scope",
            "AoA_Kuper": "aoa_kuperman_scope",
            "Prevalence_Brys": "prevalence_brys_scope",
            "Fam_Glasgow": "fam_glasgow_scope",
            "CD_SUBTLEXUS": "cd_subtlexus_scope",
            "Freq_SUBTLEXUS_Zipf": "zipf_scope",
        }
    )
    df["key"] = casefold_key(df["src_word"])
    num_cols = [
        "old20",
        "orth_n",
        "nphon",
        "nsyll",
        "nmorph",
        "phon_n",
        "ldt_rt_elp",
        "ldt_acc_elp",
        "nlett_scope",
        "aoa_kuperman_scope",
        "prevalence_brys_scope",
        "fam_glasgow_scope",
        "cd_subtlexus_scope",
        "zipf_scope",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = to_float(df[c])
    # SCOPE lists case variants as separate rows with complementary columns
    # (e.g. lowercase: AoA/frequency; uppercase: ELP form features). Coalesce by key.
    n_dup_rows = int(df["key"].duplicated().sum())
    if n_dup_rows:
        warnings.warn(
            f"SCOPE casefold duplicate rows: {n_dup_rows}; coalescing non-null values per key"
        )
        # Prefer UPPERCASE orthography as the display form when available
        df["_upper_pref"] = df["src_word"].str.isupper().astype(int)
        df = df.sort_values(["key", "_upper_pref"], ascending=[True, False])
        agg = {"src_word": "first"}
        for c in num_cols:
            if c in df.columns:
                agg[c] = "first"  # after sorting, first non-null via dropna then first below
        # Explicit non-null-first coalesce
        parts = [df.groupby("key", sort=False)["src_word"].first()]
        for c in num_cols:
            if c not in df.columns:
                continue
            parts.append(df.groupby("key", sort=False)[c].apply(lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan))
        df = pd.concat(parts, axis=1).reset_index()
    # Orth_N / Phon_N: SCOPE often codes absent lexicon entries as NA; zeros are valid counts.
    return df[["key", "src_word"] + [c for c in num_cols if c in df.columns]]
def merge_all(lanc: pd.DataFrame) -> pd.DataFrame:
    df = lanc.copy()
    sources = {
        "kuperman": load_kuperman(),
        "prevalence": load_prevalence(),
        "subtlex": load_subtlex(),
        "glasgow": load_glasgow(),
        "scope": load_scope_elp(),
    }
    provenance = {}
    for name, src in sources.items():
        before = len(df)
        # left join on key; keep Lancaster word as authority
        cols = [c for c in src.columns if c != "src_word"]
        # rename src_word to avoid clash
        src2 = src.rename(columns={"src_word": f"src_word_{name}"})
        df = df.merge(src2, on="key", how="left", validate="one_to_one")
        matched = df[f"src_word_{name}"].notna().sum() if f"src_word_{name}" in df.columns else np.nan
        provenance[name] = {
            "n_source_rows": len(src),
            "n_matched_to_lancaster": int(df[cols[1]].notna().sum()) if len(cols) > 1 else int(matched),
            "match_rule": "exact casefold after strip; no stemming/lemmatization/fuzzy match",
        }
        # more precise: for each value column
        for c in cols:
            if c == "key":
                continue
            provenance[name].setdefault("columns", {})[c] = int(df[c].notna().sum())
    (PROC / "match_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return df


def set_masks(df: pd.DataFrame, splits: dict[str, set[str]]) -> dict[str, pd.Series]:
    return {
        "lancaster_all": pd.Series(True, index=df.index),
        "eligible": df["eligible"],
        "train_2000": df["key"].isin(splits["train"]),
        "train_seen_it200": df["key"].isin(splits["train_seen_it200"]),
        "valid_200": df["key"].isin(splits["valid"]),
        "test_200": df["key"].isin(splits["test"]),
    }


def coverage_table(df: pd.DataFrame, masks: dict[str, pd.Series], cols: list[str]) -> pd.DataFrame:
    rows = []
    for set_name, mask in masks.items():
        sub = df.loc[mask]
        n = len(sub)
        row = {"word_set": set_name, "n_words": n}
        for c in cols:
            avail = int(sub[c].notna().sum())
            row[f"{c}_n"] = avail
            row[f"{c}_pct"] = avail / n if n else np.nan
        # complete-case for recommended bundles (filled later too)
        rows.append(row)
    return pd.DataFrame(rows)


def complete_case_counts(df: pd.DataFrame, masks: dict[str, pd.Series], bundles: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    for set_name, mask in masks.items():
        sub = df.loc[mask]
        n = len(sub)
        for bname, cols in bundles.items():
            ok = sub[cols].notna().all(axis=1).sum()
            rows.append(
                {
                    "word_set": set_name,
                    "bundle": bname,
                    "n_indicators": len(cols),
                    "n_words": n,
                    "n_complete": int(ok),
                    "pct_complete": ok / n if n else np.nan,
                    "columns": ",".join(cols),
                }
            )
    return pd.DataFrame(rows)


def describe_series(x: pd.Series) -> dict:
    x = x.dropna().astype(float)
    n = len(x)
    if n == 0:
        return {
            "n": 0,
            "missing_in_frame": None,
            "mean": np.nan,
            "sd": np.nan,
            "median": np.nan,
            "iqr": np.nan,
            "q1": np.nan,
            "q3": np.nan,
            "min": np.nan,
            "max": np.nan,
            "skewness": np.nan,
            "n_unique": 0,
            "pct_at_min": np.nan,
            "pct_at_max": np.nan,
        }
    q1, q3 = np.percentile(x, [25, 75])
    xmin, xmax = float(x.min()), float(x.max())
    return {
        "n": n,
        "mean": float(x.mean()),
        "sd": float(x.std(ddof=1)) if n > 1 else np.nan,
        "median": float(x.median()),
        "iqr": float(q3 - q1),
        "q1": float(q1),
        "q3": float(q3),
        "min": xmin,
        "max": xmax,
        "skewness": float(stats.skew(x, bias=False)) if n > 2 else np.nan,
        "n_unique": int(x.nunique()),
        "pct_at_min": float((x == xmin).mean()),
        "pct_at_max": float((x == xmax).mean()),
    }


def corr_matrices(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    sub = df[cols].dropna(how="any")
    n = len(sub)
    if n < 3:
        empty = pd.DataFrame(index=cols, columns=cols, dtype=float)
        return empty, empty, n
    pearson = sub.corr(method="pearson")
    spearman = sub.corr(method="spearman")
    return pearson, spearman, n


def plot_corr_heatmap(mat: pd.DataFrame, title: str, path: Path):
    fig, ax = plt.subplots(figsize=(10, 8))
    data = mat.values.astype(float)
    im = ax.imshow(data, vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
    ax.set_xticks(range(len(mat.columns)))
    ax.set_yticks(range(len(mat.index)))
    labels = [INDICATORS.get(c, {}).get("label", c) for c in mat.columns]
    ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6, color="black")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=150)
    plt.close(fig)


def plot_distributions(df: pd.DataFrame, cols: list[str], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for c in cols:
        x = df[c].dropna().astype(float)
        fig, ax = plt.subplots(figsize=(6, 4))
        if len(x) == 0:
            ax.text(0.5, 0.5, "no data", ha="center")
        else:
            ax.hist(x, bins=40, color="#4C78A8", edgecolor="white")
            ax.axvline(x.mean(), color="#E45756", linestyle="--", label=f"mean={x.mean():.2f}")
            ax.legend(fontsize=8)
        ax.set_title(INDICATORS.get(c, {}).get("label", c))
        ax.set_xlabel("Value")
        ax.set_ylabel("Count (eligible words with data)")
        fig.tight_layout()
        stem = out_dir / c
        for ext in ("png", "pdf", "svg"):
            fig.savefig(stem.with_suffix(f".{ext}"), dpi=150)
        plt.close(fig)


def sm_correlations(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        for d in SM_DIMS:
            sub = df[[c, d]].dropna()
            n = len(sub)
            if n < 3:
                r_p = r_s = p_p = p_s = np.nan
            else:
                r_p, p_p = stats.pearsonr(sub[c], sub[d])
                r_s, p_s = stats.spearmanr(sub[c], sub[d])
            rows.append(
                {
                    "indicator": c,
                    "dimension": d,
                    "n": n,
                    "pearson_r": r_p,
                    "pearson_p": p_p,
                    "spearman_r": r_s,
                    "spearman_p": p_s,
                }
            )
    return pd.DataFrame(rows)


def ridge_like_ols_cv(X: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 20261130) -> dict:
    """Simple k-fold OLS (with intercept) CV R^2 using numpy only (no sklearn)."""
    n = len(y)
    if n < k * 2:
        return {"n": n, "cv_r2_mean": np.nan, "cv_r2_sd": np.nan, "folds": []}
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)
    r2s = []
    for i in range(k):
        te = folds[i]
        tr = np.concatenate([folds[j] for j in range(k) if j != i])
        Xtr, ytr = X[tr], y[tr]
        Xte, yte = X[te], y[te]
        # add intercept
        Xtr_d = np.column_stack([np.ones(len(Xtr)), Xtr])
        Xte_d = np.column_stack([np.ones(len(Xte)), Xte])
        try:
            beta, *_ = np.linalg.lstsq(Xtr_d, ytr, rcond=None)
        except np.linalg.LinAlgError:
            r2s.append(np.nan)
            continue
        pred = Xte_d @ beta
        ss_res = np.sum((yte - pred) ** 2)
        ss_tot = np.sum((yte - yte.mean()) ** 2)
        r2s.append(1 - ss_res / ss_tot if ss_tot > 0 else np.nan)
    r2s = np.array(r2s, dtype=float)
    return {
        "n": n,
        "cv_r2_mean": float(np.nanmean(r2s)),
        "cv_r2_sd": float(np.nanstd(r2s, ddof=1)) if np.sum(np.isfinite(r2s)) > 1 else np.nan,
        "folds": [None if not np.isfinite(v) else float(v) for v in r2s],
    }


def predict_sm_from_indicators(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    sub = df[cols + SM_DIMS].dropna()
    X = sub[cols].to_numpy(dtype=float)
    # standardize predictors within the complete-case sample (exploratory)
    Xz = (X - X.mean(axis=0)) / (X.std(axis=0, ddof=0) + 1e-12)
    for d in SM_DIMS:
        y = sub[d].to_numpy(dtype=float)
        cv = ridge_like_ols_cv(Xz, y)
        rows.append({"target": d, "predictors": ",".join(cols), **{k: v for k, v in cv.items() if k != "folds"}, "fold_r2": json.dumps(cv["folds"])})
    # multivariate: predict all 11 dims separately already; also mean R2
    return pd.DataFrame(rows)


def compare_distributions(df: pd.DataFrame, cols: list[str], masks: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    ref = df.loc[masks["eligible"]]
    for set_name in ("train_2000", "train_seen_it200", "valid_200", "test_200"):
        sub = df.loc[masks[set_name]]
        for c in cols + SM_DIMS:
            a = ref[c].dropna().astype(float)
            b = sub[c].dropna().astype(float)
            if len(a) > 10 and len(b) > 5:
                # KS test (exploratory)
                ks = stats.ks_2samp(a, b)
                # mean difference
                md = float(b.mean() - a.mean())
                # Cohen's d (b vs a)
                pooled = math.sqrt(((len(a) - 1) * a.std(ddof=1) ** 2 + (len(b) - 1) * b.std(ddof=1) ** 2) / (len(a) + len(b) - 2))
                d = md / pooled if pooled > 0 else np.nan
                p = float(ks.pvalue)
                stat = float(ks.statistic)
            else:
                md = d = p = stat = np.nan
            rows.append(
                {
                    "word_set": set_name,
                    "variable": c,
                    "n_ref_eligible": int(a.shape[0]) if len(a) else 0,
                    "n_set": int(b.shape[0]) if len(b) else 0,
                    "mean_eligible": float(a.mean()) if len(a) else np.nan,
                    "mean_set": float(b.mean()) if len(b) else np.nan,
                    "mean_diff_set_minus_eligible": md,
                    "cohens_d": d,
                    "ks_stat": stat,
                    "ks_p": p,
                }
            )
    return pd.DataFrame(rows)


def scaling_exploration(df: pd.DataFrame, cols: list[str], train_mask: pd.Series) -> pd.DataFrame:
    """Explore 0–5 transforms fitted on TRAIN only (no leakage into valid/test)."""
    rows = []
    train = df.loc[train_mask]
    methods = []

    def minmax(x, lo, hi):
        if hi == lo:
            return np.full_like(x, 2.5, dtype=float)
        return 5.0 * (x - lo) / (hi - lo)

    def winsor_minmax(x, lo, hi):
        xw = np.clip(x, lo, hi)
        return minmax(xw, lo, hi)

    for c in cols:
        x_tr = train[c].dropna().astype(float)
        if len(x_tr) < 10:
            continue
        # fit stats on train
        t_min, t_max = float(x_tr.min()), float(x_tr.max())
        t_q01, t_q99 = np.percentile(x_tr, [1, 99])
        t_q05, t_q95 = np.percentile(x_tr, [5, 95])
        # optional log1p for skewed positive vars
        use_log = c in ("ldt_rt_elp", "orth_n", "phon_n") or (x_tr.min() >= 0 and stats.skew(x_tr, bias=False) > 1.5)
        x_all = df[c].astype(float)
        raw = x_all.to_numpy()
        if use_log:
            # log1p requires >= -1+eps; for RT/counts use log1p of raw
            raw_t = np.log1p(np.clip(raw, 0, None))
            x_tr_t = np.log1p(np.clip(x_tr.to_numpy(), 0, None))
            t_min, t_max = float(np.nanmin(x_tr_t)), float(np.nanmax(x_tr_t))
            t_q01, t_q99 = np.percentile(x_tr_t[np.isfinite(x_tr_t)], [1, 99])
        else:
            raw_t = raw
            x_tr_t = x_tr.to_numpy()

        transforms = {
            "minmax_train": minmax(raw_t, t_min, t_max),
            "winsor01_99_minmax_train": winsor_minmax(raw_t, t_q01, t_q99),
            "percentile_train": None,  # filled below
        }
        # percentile: map via empirical CDF of train
        # For each value, fraction of train <= value, then *5
        tr_sorted = np.sort(x_tr_t[np.isfinite(x_tr_t)])
        def ecdf_pct(v):
            # 0–5 based on train ecdf
            if not np.isfinite(v):
                return np.nan
            # percentile rank
            r = np.searchsorted(tr_sorted, v, side="right") / len(tr_sorted)
            return 5.0 * r
        transforms["percentile_train"] = np.array([ecdf_pct(v) if np.isfinite(v) else np.nan for v in raw_t])

        for method, vals in transforms.items():
            s = pd.Series(vals)
            s_valid = s.dropna()
            rows.append(
                {
                    "indicator": c,
                    "method": method,
                    "log1p_before_scale": bool(use_log),
                    "train_fit_n": int(len(x_tr)),
                    "n_scaled_nonnull": int(s_valid.shape[0]),
                    "scaled_mean": float(s_valid.mean()) if len(s_valid) else np.nan,
                    "scaled_sd": float(s_valid.std(ddof=1)) if len(s_valid) > 1 else np.nan,
                    "scaled_min": float(s_valid.min()) if len(s_valid) else np.nan,
                    "scaled_max": float(s_valid.max()) if len(s_valid) else np.nan,
                    "pct_below_0": float((s_valid < 0).mean()) if len(s_valid) else np.nan,
                    "pct_above_5": float((s_valid > 5).mean()) if len(s_valid) else np.nan,
                    "pct_at_0": float((s_valid <= 0).mean()) if len(s_valid) else np.nan,
                    "pct_at_5": float((s_valid >= 5).mean()) if len(s_valid) else np.nan,
                    "skewness": float(stats.skew(s_valid, bias=False)) if len(s_valid) > 2 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def token_budget_note(n_dims: int) -> dict:
    """Compare answer token footprint vs 11-dim sensorimotor format (approx)."""
    # Existing answer example from pretrain_checks ~101 loss tokens for 11 lines
    # Approximate: each line "Name: X.XX\n"
    per_line_chars = 18  # rough
    return {
        "sensorimotor_dims": 11,
        "sensorimotor_answer_loss_tokens_observed": 101,
        "candidate_n_dims": n_dims,
        "approx_answer_loss_tokens_linear": round(101 * n_dims / 11, 1),
        "note": "Prompt length grows with dimension definitions; answer length roughly linear in n dims. Exact tokenization deferred to Phase 1B.",
    }


def main():
    for d in (PROC, TABLES, FIGS / "distributions", FIGS / "heatmaps", FIGS / "representativeness"):
        d.mkdir(parents=True, exist_ok=True)

    print("Loading Lancaster + exclusions...")
    lanc = apply_existing_exclusions(load_lancaster())
    splits = load_splits()
    print("Merging candidate databases...")
    df = merge_all(lanc)
    masks = set_masks(df, splits)

    # Save matched table (eligible + split flags)
    df["in_train"] = masks["train_2000"]
    df["in_valid"] = masks["valid_200"]
    df["in_test"] = masks["test_200"]
    df["in_train_seen_it200"] = masks["train_seen_it200"]
    out_cols = (
        ["word", "key", "eligible", "exclusion_reason", "has_space", "has_hyphen", "nlett"]
        + SM_DIMS
        + CANDIDATE_COLS
        + [c for c in AUX_COLS if c in df.columns]
        + ["in_train", "in_valid", "in_test", "in_train_seen_it200"]
    )
    # concreteness may be absent if not in SCOPE dump — skip missing
    out_cols = [c for c in out_cols if c in df.columns]
    matched_path = PROC / "lancaster_matched_indicators.csv"
    df[out_cols].to_csv(matched_path, index=False)
    print("Wrote", matched_path)

    # Cross-check original vs SCOPE for overlapping vars
    cross = []
    for a, b in [
        ("aoa_kuperman", "aoa_kuperman_scope"),
        ("prevalence_brys", "prevalence_brys_scope"),
        ("fam_glasgow", "fam_glasgow_scope"),
        ("zipf_subtlex", "zipf_scope"),
        ("nlett", "nlett_scope"),
    ]:
        if a not in df.columns or b not in df.columns:
            continue
        sub = df[[a, b]].dropna()
        if len(sub) < 3:
            continue
        r, p = stats.pearsonr(sub[a], sub[b])
        cross.append(
            {
                "original": a,
                "scope": b,
                "n_overlap": len(sub),
                "pearson_r": r,
                "mean_abs_diff": float((sub[a] - sub[b]).abs().mean()),
            }
        )
    pd.DataFrame(cross).to_csv(TABLES / "original_vs_scope_crosscheck.csv", index=False)

    # Coverage
    cov = coverage_table(df, masks, CANDIDATE_COLS)
    cov.to_csv(TABLES / "coverage_by_word_set.csv", index=False)

    bundles = {
        "controlA_full": ["aoa_kuperman", "prevalence_brys", "fam_glasgow", "ldt_rt_elp", "ldt_acc_elp"],
        "controlA_core": ["aoa_kuperman", "prevalence_brys", "ldt_rt_elp", "ldt_acc_elp"],
        "controlA_no_glasgow": ["aoa_kuperman", "prevalence_brys", "ldt_rt_elp", "ldt_acc_elp"],
        "controlB_full": [
            "zipf_subtlex",
            "lg10cd_subtlex",
            "orth_n",
            "old20",
            "nlett",
            "nmorph",
            "nphon",
            "nsyll",
            "phon_n",
        ],
        "controlB_core": ["zipf_subtlex", "lg10cd_subtlex", "old20", "nlett", "nmorph", "nphon", "nsyll"],
        "controlB_minimal": ["zipf_subtlex", "lg10cd_subtlex", "old20", "nlett", "nsyll"],
        "controlAB_core": [
            "aoa_kuperman",
            "prevalence_brys",
            "ldt_rt_elp",
            "zipf_subtlex",
            "lg10cd_subtlex",
            "old20",
            "nlett",
            "nsyll",
        ],
        "controlA_aoa_prev": ["aoa_kuperman", "prevalence_brys"],
        "controlB_freq_form": ["zipf_subtlex", "lg10cd_subtlex", "nlett", "old20"],
    }
    cc = complete_case_counts(df, masks, bundles)
    cc.to_csv(TABLES / "complete_case_bundles.csv", index=False)

    # Descriptives on eligible words
    desc_rows = []
    elig = df.loc[masks["eligible"]]
    for c in CANDIDATE_COLS:
        d = describe_series(elig[c])
        d.update(
            {
                "indicator": c,
                "label": INDICATORS[c]["label"],
                "control": INDICATORS[c]["control"],
                "n_eligible": int(masks["eligible"].sum()),
                "missing_rate_eligible": 1 - d["n"] / masks["eligible"].sum(),
            }
        )
        desc_rows.append(d)
    desc = pd.DataFrame(desc_rows)
    desc.to_csv(TABLES / "descriptives_eligible.csv", index=False)

    # Also descriptives on train complete-ish
    desc_train_rows = []
    train = df.loc[masks["train_2000"]]
    for c in CANDIDATE_COLS:
        d = describe_series(train[c])
        d.update(
            {
                "indicator": c,
                "n_train": 2000,
                "missing_rate_train": 1 - d["n"] / 2000,
            }
        )
        desc_train_rows.append(d)
    pd.DataFrame(desc_train_rows).to_csv(TABLES / "descriptives_train2000.csv", index=False)

    print("Correlations...")
    # Use eligible complete cases per pair is done by corr(); for matrix use pairwise? User asked correlation matrix — use complete case across all candidate cols on eligible
    pearson, spearman, n_cc = corr_matrices(elig, CANDIDATE_COLS)
    pearson.to_csv(TABLES / "corr_pearson_indicators_eligible_completecase.csv")
    spearman.to_csv(TABLES / "corr_spearman_indicators_eligible_completecase.csv")
    (TABLES / "corr_completecase_n.json").write_text(json.dumps({"n_complete_case_all_candidates": n_cc}) + "\n")
    # Pairwise n and r (more informative given missingness)
    pair_rows = []
    for i, a in enumerate(CANDIDATE_COLS):
        for b in CANDIDATE_COLS[i:]:
            sub = elig[[a, b]].dropna()
            n = len(sub)
            if n < 3:
                rp = rs = np.nan
            else:
                rp = stats.pearsonr(sub[a], sub[b])[0]
                rs = stats.spearmanr(sub[a], sub[b])[0]
            pair_rows.append({"a": a, "b": b, "n": n, "pearson_r": rp, "spearman_r": rs})
    pd.DataFrame(pair_rows).to_csv(TABLES / "corr_pairwise_indicators_eligible.csv", index=False)

    plot_corr_heatmap(
        pearson,
        f"Pearson correlations (eligible complete-case, n={n_cc})",
        FIGS / "heatmaps/corr_pearson_indicators",
    )
    plot_corr_heatmap(
        spearman,
        f"Spearman correlations (eligible complete-case, n={n_cc})",
        FIGS / "heatmaps/corr_spearman_indicators",
    )

    # SM correlations on eligible
    sm_corr = sm_correlations(elig, CANDIDATE_COLS)
    sm_corr.to_csv(TABLES / "corr_indicators_vs_sensorimotor_eligible.csv", index=False)
    # Heatmap indicator x SM (Pearson)
    piv = sm_corr.pivot(index="indicator", columns="dimension", values="pearson_r")
    piv = piv.reindex(index=CANDIDATE_COLS, columns=SM_DIMS)
    fig, ax = plt.subplots(figsize=(11, 8))
    im = ax.imshow(piv.values.astype(float), vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
    ax.set_xticks(range(len(SM_DIMS)))
    ax.set_yticks(range(len(CANDIDATE_COLS)))
    ax.set_xticklabels(SM_DIMS, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels([INDICATORS[c]["label"] for c in CANDIDATE_COLS], fontsize=8)
    ax.set_title("Pearson r: candidate indicators vs Lancaster sensorimotor dims (eligible)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIGS / f"heatmaps/corr_indicators_vs_sm.{ext}", dpi=150)
    plt.close(fig)

    # Regression: predict each SM dim from Control A / B cores
    print("CV regression...")
    reg_frames = []
    for name, cols in {
        "controlA_core": bundles["controlA_core"],
        "controlB_core": bundles["controlB_core"],
        "controlAB_core": bundles["controlAB_core"],
        "controlA_aoa_prev": bundles["controlA_aoa_prev"],
        "controlB_freq_form": bundles["controlB_freq_form"],
    }.items():
        reg = predict_sm_from_indicators(elig, cols)
        reg.insert(0, "bundle", name)
        reg_frames.append(reg)
    reg_all = pd.concat(reg_frames, ignore_index=True)
    reg_all.to_csv(TABLES / "cv_regression_predict_sensorimotor.csv", index=False)

    # Representativeness
    print("Representativeness...")
    rep = compare_distributions(df, CANDIDATE_COLS, masks)
    rep.to_csv(TABLES / "representativeness_vs_eligible.csv", index=False)

    # Complete-case bias: compare SM means for words with full ControlA_core vs all eligible
    bias_rows = []
    for bname, cols in [("controlA_core", bundles["controlA_core"]), ("controlB_core", bundles["controlB_core"]), ("controlAB_core", bundles["controlAB_core"])]:
        m = masks["eligible"] & df[cols].notna().all(axis=1)
        sub = df.loc[m]
        ref = df.loc[masks["eligible"]]
        for d in SM_DIMS + cols:
            a = ref[d].dropna().astype(float)
            b = sub[d].dropna().astype(float)
            bias_rows.append(
                {
                    "bundle": bname,
                    "variable": d,
                    "n_complete": len(b),
                    "n_eligible_nonnull": len(a),
                    "mean_eligible": float(a.mean()) if len(a) else np.nan,
                    "mean_complete": float(b.mean()) if len(b) else np.nan,
                    "mean_diff": float(b.mean() - a.mean()) if len(a) and len(b) else np.nan,
                }
            )
    pd.DataFrame(bias_rows).to_csv(TABLES / "complete_case_selection_bias.csv", index=False)

    # Distributions
    print("Figures...")
    plot_distributions(elig, CANDIDATE_COLS, FIGS / "distributions")

    # Scaling exploration
    print("Scaling exploration...")
    scaling = scaling_exploration(df, CANDIDATE_COLS, masks["train_2000"])
    scaling.to_csv(TABLES / "scaling_exploration_train_fit.csv", index=False)

    # Scenario summary for report
    scenarios = []
    for set_name in masks:
        row = {"word_set": set_name, "n_words": int(masks[set_name].sum())}
        for bname, cols in bundles.items():
            sub = df.loc[masks[set_name]]
            row[f"{bname}_complete"] = int(sub[cols].notna().all(axis=1).sum())
        scenarios.append(row)
    pd.DataFrame(scenarios).to_csv(TABLES / "scenario_complete_counts.csv", index=False)

    # Indicator dictionary
    dict_rows = []
    for k, meta in INDICATORS.items():
        dict_rows.append({"indicator_id": k, **meta})
    pd.DataFrame(dict_rows).to_csv(TABLES / "indicator_dictionary.csv", index=False)

    # Token budget notes for proposed sets
    token_notes = {
        "controlA_core": token_budget_note(4),
        "controlB_core": token_budget_note(7),
        "controlB_minimal": token_budget_note(5),
        "controlAB_core": token_budget_note(8),
        "sensorimotor_reference": token_budget_note(11),
    }
    (TABLES / "token_budget_estimates.json").write_text(json.dumps(token_notes, indent=2) + "\n")

    # Summary JSON for report generation
    summary = {
        "created_at_utc": utc_now(),
        "n_lancaster": int(len(df)),
        "n_eligible": int(masks["eligible"].sum()),
        "splits": {k: int(v.sum()) if hasattr(v, "sum") else len(v) for k, v in masks.items()},
        "coverage_train_pct": {
            c: float(df.loc[masks["train_2000"], c].notna().mean()) for c in CANDIDATE_COLS
        },
        "complete_train": {
            b: int(df.loc[masks["train_2000"], cols].notna().all(axis=1).sum())
            for b, cols in bundles.items()
        },
        "complete_valid": {
            b: int(df.loc[masks["valid_200"], cols].notna().all(axis=1).sum())
            for b, cols in bundles.items()
        },
        "complete_test": {
            b: int(df.loc[masks["test_200"], cols].notna().all(axis=1).sum())
            for b, cols in bundles.items()
        },
        "corr_completecase_n_all_candidates": n_cc,
        "cv_reg_mean_r2": {
            b: float(reg_all.loc[reg_all.bundle == b, "cv_r2_mean"].mean())
            for b in reg_all.bundle.unique()
        },
        "matching_rules": {
            "normalization": "strip + casefold",
            "no_fuzzy": True,
            "no_stemming": True,
            "no_lemmatization": True,
            "glasgow": "bare words only (rows with parentheses excluded)",
            "hyphenated": "exact string match only",
            "multiword": "space-containing Lancaster items typically unmatched in single-word DBs",
            "pos": "databases without sense/POS disambiguation joined at orthographic form level; duplicates collapsed keeping first",
        },
    }
    (PROC / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Done. Summary written to", PROC / "analysis_summary.json")


if __name__ == "__main__":
    main()
