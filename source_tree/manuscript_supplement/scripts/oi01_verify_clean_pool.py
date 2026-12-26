"""OI-01: derivation of the Valid/Test replacement pool (clean_pool = 13,207 words).

Re-traces, in memory and read-only, the set operations of phase2a/scripts/prepare_data.py
(lines 109-161, section "1. leak audit") and compares the result with the saved
phase2a/data/audit/leak_audit_summary.json. Nothing under phase2a/ is written; the data split
is not regenerated. Outputs go to manuscript_supplement/analysis/oi01_clean_pool/.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "manuscript_supplement" / "analysis" / "oi01_clean_pool"
CB_CANDIDATES = ["zipf_subtlex", "lg10cd_subtlex", "nlett", "old20", "orth_n", "phon_n", "nphon", "nsyll", "nmorph"]
REPLACEMENT_SEED = 20261215


def keys(df, col="word"):
    return set(df[col].astype(str).str.casefold())


def read_words(path, col="word"):
    return keys(pd.read_csv(ROOT / path, dtype=str, keep_default_na=False), col)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pool = pd.read_csv(ROOT / "phase1b2/processed/common_complete_words.csv", keep_default_na=False, na_values=[""])
    pool["key"] = pool["word"].str.casefold()
    sp = {s: pd.read_csv(ROOT / f"phase1b2/processed/splits/{s}.csv", keep_default_na=False, na_values=[""])
          for s in ("train", "valid", "test")}
    for d in sp.values():
        d["key"] = d["word"].str.casefold()

    matched = pd.read_csv(ROOT / "phase1a/processed/lancaster_matched_indicators.csv", dtype=str,
                          keep_default_na=False)
    p1b_train = read_words("phase1b/processed/splits/train.csv")
    m = matched[matched.key.str.casefold().isin(p1b_train) & matched.eligible.str.lower().isin(["true", "1"])]
    cb_design = set(m.loc[(m[CB_CANDIDATES].replace("", np.nan).notna()).all(axis=1), "key"].str.casefold())
    wat_family = pd.read_csv(ROOT / "configs/wat_word_family.csv", dtype=str)
    sources = {
        "phase1b_train": (p1b_train, True),
        "phase1b2_controlB_design_words": (cb_design, True),
        "phase1b2_train": (keys(sp["train"]), True),
        "pilot_train": (read_words("data/processed/splits/train.csv"), True),
        "pilot_train_seen_by_it200": (set(w.casefold() for w in (ROOT / "phase1a/processed/train_words_seen_by_it200.txt")
                                          .read_text().split()), True),
        "pilot_control_shuffled_train": (read_words("data/processed/control_shuffled/splits/train_shuffled.csv"), True),
        "pilot_valid": (read_words("data/processed/splits/valid.csv"), True),
        "pilot_valid_ckpt50": (read_words("data/processed/splits/valid_ckpt50.csv"), True),
        "pilot_test": (read_words("data/processed/splits/test.csv"), True),
        "phase1b_valid": (read_words("phase1b/processed/splits/valid.csv"), False),
        "phase1b_test": (read_words("phase1b/processed/splits/test.csv"), False),
        "wat_family_excluded": (set(wat_family.loc[wat_family.decision == "exclude", "word"].str.casefold()), True),
    }

    pool_keys = set(pool.key)
    rows = []
    for name, (s, wl) in sources.items():
        rows.append({"source": name, "word_level_use": wl, "n_source": len(s), "n_in_common_pool": len(s & pool_keys)})
    used_before = pool_keys & set().union(*(s for s, _ in sources.values()))
    p1b2_splits = set(sp["valid"].key) | set(sp["test"].key) | set(sp["train"].key)
    clean = pool[~pool.key.isin(used_before | p1b2_splits)].sort_values("word").reset_index(drop=True)

    excluded_union = set().union(*(s for s, wl in sources.values() if wl)) - keys(sp["train"])
    flagged = {s: sorted(set(sp[s].key) & excluded_union) for s in ("valid", "test")}
    perm = np.random.default_rng(REPLACEMENT_SEED).permutation(len(clean))
    nv, nt = len(flagged["valid"]), len(flagged["test"])
    repl_v = sorted(clean.iloc[perm[:nv]].word)
    repl_t = sorted(clean.iloc[perm[nv:nv + nt]].word)

    saved = json.loads((ROOT / "phase2a/data/audit/leak_audit_summary.json").read_text())
    steps = pd.DataFrame([
        {"step": "common complete pool (phase1b2/processed/common_complete_words.csv)", "n_words": len(pool_keys)},
        {"step": "pool words used before in any listed source (union of 12 sources incl. aggregate-only Phase 1B valid/test)",
         "n_words": len(used_before)},
        {"step": "Phase 1B.2 Train/Valid/Test words (2,400)", "n_words": len(p1b2_splits)},
        {"step": "union removed from pool", "n_words": len(used_before | p1b2_splits)},
        {"step": "clean pool = pool minus union", "n_words": len(clean)},
    ])
    checks = pd.DataFrame([
        {"item": "clean_pool_size", "recomputed": len(clean), "saved": saved["clean_pool_size"]},
        {"item": "n_flagged_valid", "recomputed": nv, "saved": saved["n_replaced"]["valid"]},
        {"item": "n_flagged_test", "recomputed": nt, "saved": saved["n_replaced"]["test"]},
        {"item": "flagged_valid_words", "recomputed": "|".join(flagged["valid"]),
         "saved": "|".join(sorted(w.casefold() for w in saved["flagged_phase1b2_valid"]))},
        {"item": "flagged_test_words", "recomputed": "|".join(flagged["test"]),
         "saved": "|".join(sorted(w.casefold() for w in saved["flagged_phase1b2_test"]))},
        {"item": "replacement_valid_words", "recomputed": "|".join(repl_v), "saved": "|".join(saved["replacements_valid"])},
        {"item": "replacement_test_words", "recomputed": "|".join(repl_t), "saved": "|".join(saved["replacements_test"])},
    ])
    checks["match"] = checks.recomputed.astype(str) == checks.saved.astype(str)
    pd.DataFrame(rows).to_csv(OUT / "oi01_sources.csv", index=False)
    steps.to_csv(OUT / "oi01_derivation_steps.csv", index=False)
    checks.to_csv(OUT / "oi01_checks.csv", index=False)
    print(steps.to_string(index=False))
    print(checks[["item", "match"]].to_string(index=False))
    if not checks.match.all():
        raise SystemExit("mismatch")


if __name__ == "__main__":
    main()
