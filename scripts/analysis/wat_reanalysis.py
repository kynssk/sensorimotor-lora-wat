"""Exploratory WAT re-analysis (added after the main measurement; existing outputs are not modified).

Usage: python scripts/wat_reanalysis.py [--out analysis/wat_reanalysis]

Reads results/{baseline,finetuned}/wat/main_v2/raw.jsonl (+ data/processed/wat_plans/main_v2.csv).

Datasets (a trial is the unit; each trial is a stochastic generation from ONE model, not an independent individual):
  orig_base / orig_ft / orig_common   original loose criterion (parser of run_wat.py): all three words parsed once,
                                      in range, and the response not truncated. common = valid in both conditions.
  relaxed_base / relaxed_ft / relaxed_common
                                      relaxed criterion: every word has a unique in-range coordinate somewhere in the
                                      raw response; trailing/unrelated text and missing end-of-turn are tolerated.
                                      A word with two DIFFERENT coordinates is excluded; identical repeats are allowed
                                      and flagged (repeated_identical). The same rule is applied to both conditions.

Outputs under --out:
  data/trial_level_<condition>.csv        per trial: plan info, original and relaxed parse results, flags
  data/dataset_membership.csv, consistency_checks.json
  data/anova_input_*.csv                  wide inputs for scripts/wat_anova.R (trial id kept; no imputation)
  tables/descriptives_*.csv, tables/sensitivity_counts.csv, tables/betweenness_*.csv,
  tables/paired_diff_change.csv           paired t-tests on within-trial differences (exploratory)
Inferential statistics here are exploratory and cannot generalise beyond this single model/training run.
"""

import argparse
import json
import re
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from analyze_wat import CATS, classify
from common import ROOT, now_utc

WORDS = ["Joy", "Surprise", "Sadness"]
LO, HI = -10.0, 10.0
NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
CONDS = ["baseline", "finetuned"]
CODE = {"baseline": "base", "finetuned": "ft"}


def relaxed_parse(text):
    """Return per-word status, coordinate, occurrences; no repair of anything."""
    out = {}
    for w in WORDS:
        pat = re.compile(rf"(?<![A-Za-z]){w}\s*:\s*\(\s*({NUM})\s*,\s*({NUM})\s*\)", re.I)
        occ = [(float(m.group(1)), float(m.group(2))) for m in pat.finditer(text)]
        distinct = sorted(set(occ))
        if not occ:
            out[w] = {"status": "missing", "xy": None, "n_occ": 0}
        elif len(distinct) > 1:
            out[w] = {"status": "conflicting", "xy": None, "n_occ": len(occ)}
        else:
            x, y = distinct[0]
            ok = LO <= x <= HI and LO <= y <= HI
            out[w] = {"status": "ok" if ok else "out_of_range", "xy": (x, y) if ok else None, "n_occ": len(occ)}
    return out


def load_condition(cond):
    recs = [json.loads(l) for l in open(ROOT / f"results/{cond}/wat/main_v2/raw.jsonl", encoding="utf-8")]
    rows = []
    for r in sorted(recs, key=lambda r: r["trial"]):
        rp = relaxed_parse(r["response"])
        row = {"trial": r["trial"], "order": "|".join(r["order"]), "seed": r["seed"],
               "finish_reason": r["finish_reason"], "truncated": bool(r["truncated"]),
               "strict_format": bool(r["strict_format"]), "generation_tokens": r["generation_tokens"],
               "orig_valid": (not r["word_issues"]) and (not r["truncated"]),
               "relaxed_valid": all(rp[w]["status"] == "ok" for w in WORDS),
               "repeated_identical": any(rp[w]["status"] == "ok" and rp[w]["n_occ"] > 1 for w in WORDS),
               "n_conflicting_words": sum(rp[w]["status"] == "conflicting" for w in WORDS),
               "n_missing_words": sum(rp[w]["status"] == "missing" for w in WORDS),
               "n_out_of_range_words": sum(rp[w]["status"] == "out_of_range" for w in WORDS)}
        for w in WORDS:
            c = r["coordinates"][w]
            row[f"orig_{w}_x"], row[f"orig_{w}_y"] = (c[0], c[1]) if c else (np.nan, np.nan)
            xy = rp[w]["xy"]
            row[f"rel_{w}_x"], row[f"rel_{w}_y"] = xy if xy else (np.nan, np.nan)
            row[f"rel_{w}_status"], row[f"rel_{w}_n_occ"] = rp[w]["status"], rp[w]["n_occ"]
        rows.append(row)
    return pd.DataFrame(rows)


def long_view(df, prefix, trials):
    sub = df[df.trial.isin(trials)]
    return sub[["trial"] + [f"{prefix}_{w}_{a}" for w in WORDS for a in "xy"]].rename(
        columns=lambda c: c.replace(f"{prefix}_", ""))


def desc_rows(name, cond, d):
    rows = []
    for w in WORDS:
        for a in "xy":
            s = d[f"{w}_{a}"].astype(float)
            rows.append({"dataset": name, "condition": cond, "word": w, "axis": a, "n": len(s), "mean": s.mean(),
                         "sd": s.std(ddof=1), "median": s.median(), "min": s.min(), "max": s.max(),
                         "n_unique_values": s.nunique()})
    return rows


def diff_rows(name, cond, d):
    rows = []
    for a in "xy":
        for p, q in (("Joy", "Surprise"), ("Joy", "Sadness"), ("Surprise", "Sadness")):
            v = d[f"{p}_{a}"].astype(float) - d[f"{q}_{a}"].astype(float)
            rows.append({"dataset": name, "condition": cond, "axis": a, "difference": f"{p} - {q}", "n": len(v),
                         "mean": v.mean(), "sd": v.std(ddof=1), "median": v.median(),
                         "prop_positive": (v > 0).mean(), "prop_zero": (v == 0).mean()})
    return rows


def between_rows(name, cond, d):
    rows = []
    for a in "xy":
        cats = [classify(m, j, s) for m, j, s in zip(d[f"Surprise_{a}"], d[f"Joy_{a}"], d[f"Sadness_{a}"])]
        mids = [(j != s) and (m == (j + s) / 2) for m, j, s in zip(d[f"Surprise_{a}"], d[f"Joy_{a}"], d[f"Sadness_{a}"])]
        r = {"dataset": name, "condition": cond, "axis": a, "n": len(cats)}
        for k in CATS:
            r[f"n_{k}"] = cats.count(k)
            r[f"prop_{k}"] = cats.count(k) / len(cats) if cats else np.nan
        r["n_exact_midpoint"] = int(sum(mids))
        r["prop_exact_midpoint"] = sum(mids) / len(mids) if mids else np.nan
        rows.append(r)
    return rows


def paired_changes(name, base, ft):
    """Within-trial differences; change = (ft difference) - (base difference); paired t on the change."""
    rows = []
    pairs = (("Joy", "Surprise"), ("Joy", "Sadness"), ("Surprise", "Sadness"))
    for a in "xy":
        block = []
        for p, q in pairs:
            db = (base[f"{p}_{a}"] - base[f"{q}_{a}"]).to_numpy(float)
            df_ = (ft[f"{p}_{a}"] - ft[f"{q}_{a}"]).to_numpy(float)
            ch = df_ - db
            n = len(ch)
            m, sd = ch.mean(), ch.std(ddof=1)
            se = sd / np.sqrt(n)
            tcrit = stats.t.ppf(0.975, n - 1)
            if sd == 0:
                t_, pval, dz = np.nan, np.nan, np.nan
            else:
                t_, pval = stats.ttest_1samp(ch, 0.0)
                dz = m / sd
            block.append({"dataset": name, "axis": a, "difference": f"{p} - {q}", "n_trials": n,
                          "mean_before": db.mean(), "mean_after": df_.mean(), "mean_change_after_minus_before": m,
                          "ci95_low": m - tcrit * se, "ci95_high": m + tcrit * se, "t": t_, "df": n - 1,
                          "p_uncorrected": pval, "cohens_dz": dz})
        ps = [b["p_uncorrected"] for b in block]
        order = np.argsort(ps)
        holm = [np.nan] * 3
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (3 - rank) * ps[i]))
            holm[i] = running
        for b, h in zip(block, holm):
            b["p_holm_within_axis"] = h
        rows += block
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="analysis/wat_reanalysis")
    args = ap.parse_args()
    out = ROOT / args.out
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)

    raw = {c: load_condition(c) for c in CONDS}
    plan = pd.read_csv(ROOT / "data/processed/wat_plans/main_v2.csv", dtype={"order": str}, keep_default_na=False)
    checks = {"created_at_utc": now_utc()}
    b, f = raw["baseline"], raw["finetuned"]
    checks["n_trials"] = {c: len(raw[c]) for c in CONDS}
    checks["trial_ids_identical"] = bool((b.trial.to_numpy() == f.trial.to_numpy()).all())
    checks["orders_identical_between_conditions"] = bool((b.order == f.order).all())
    checks["seeds_identical_between_conditions"] = bool((b.seed == f.seed).all())
    for c in CONDS:
        checks[f"{c}_matches_plan"] = bool((raw[c].trial.to_numpy() == plan.trial.to_numpy()).all()
                                           and (raw[c].order.to_numpy() == plan.order.to_numpy()).all()
                                           and (raw[c].seed.to_numpy() == plan.seed.to_numpy()).all())
    checks["order_counts"] = plan.order.value_counts().sort_index().to_dict()

    # Is the relaxed set a superset of the original one? Not necessarily: the original parser ignores a line
    # with glued junk (e.g. "Joy: (6, 9) ouff"), so a later conflicting "Joy: (2, 8)" line counted as a single
    # answer; the relaxed rule (different coordinates for one word -> exclude) removes such trials.
    for c, d in raw.items():
        v = d[d.orig_valid]
        both = v[v.relaxed_valid]
        same = all(np.allclose(both[f"orig_{w}_{a}"], both[f"rel_{w}_{a}"]) for w in WORDS for a in "xy")
        checks[f"{c}_orig_valid_but_relaxed_invalid_trials"] = [int(t) for t in v.trial[~v.relaxed_valid]]
        checks[f"{c}_coordinates_identical_when_valid_in_both"] = bool(same)

    sets = {}
    for pref, col in (("orig", "orig_valid"), ("relaxed", "relaxed_valid")):
        vb = set(b.trial[b[col]])
        vf = set(f.trial[f[col]])
        common = sorted(vb & vf)
        sets[f"{pref}_base"] = ("baseline", sorted(vb), pref)
        sets[f"{pref}_ft"] = ("finetuned", sorted(vf), pref)
        sets[f"{pref}_common_base"] = ("baseline", common, pref)
        sets[f"{pref}_common_ft"] = ("finetuned", common, pref)
    checks["n_trials_by_dataset"] = {k: len(v[1]) for k, v in sets.items()}
    ntr = len(b)
    cnt = []
    for c, d in raw.items():
        cnt.append({"condition": c, "n_trials": ntr, "orig_valid": int(d.orig_valid.sum()),
                    "relaxed_valid": int(d.relaxed_valid.sum()),
                    "gained_by_relaxation": int((d.relaxed_valid & ~d.orig_valid).sum()),
                    "relaxed_valid_with_identical_repeats": int((d.relaxed_valid & d.repeated_identical).sum()),
                    "relaxed_valid_but_truncated": int((d.relaxed_valid & d.truncated).sum()),
                    "relaxed_valid_but_not_strict_format": int((d.relaxed_valid & ~d.strict_format).sum()),
                    "excluded_missing_word": int((~d.relaxed_valid & (d.n_missing_words > 0)).sum()),
                    "excluded_conflicting_coordinates": int((~d.relaxed_valid & (d.n_conflicting_words > 0)).sum()),
                    "excluded_out_of_range": int((~d.relaxed_valid & (d.n_out_of_range_words > 0)).sum())})
    for pref in ("orig", "relaxed"):
        cnt.append({"condition": f"common_{pref}", "n_trials": ntr, f"{pref}_valid": len(sets[f"{pref}_common_base"][1])})
    pd.DataFrame(cnt).to_csv(out / "tables/sensitivity_counts.csv", index=False)

    # trial-level files and membership
    mem = pd.DataFrame({"trial": b.trial})
    for pref, col in (("orig", "orig_valid"), ("relaxed", "relaxed_valid")):
        mem[f"{pref}_valid_base"] = b[col].to_numpy()
        mem[f"{pref}_valid_ft"] = f[col].to_numpy()
        mem[f"{pref}_common"] = (b[col] & f[col]).to_numpy()
    mem.to_csv(out / "data/dataset_membership.csv", index=False)
    for c, d in raw.items():
        d.to_csv(out / f"data/trial_level_{c}.csv", index=False)

    # wide tables per dataset
    wide = {}
    for pref in ("orig", "relaxed"):
        wide[f"{pref}_base"] = long_view(b, "orig" if pref == "orig" else "rel", sets[f"{pref}_base"][1])
        wide[f"{pref}_ft"] = long_view(f, "orig" if pref == "orig" else "rel", sets[f"{pref}_ft"][1])
        com = sets[f"{pref}_common_base"][1]
        wide[f"{pref}_common_base"] = long_view(b, "orig" if pref == "orig" else "rel", com)
        wide[f"{pref}_common_ft"] = long_view(f, "orig" if pref == "orig" else "rel", com)
    for k, v in wide.items():
        v.to_csv(out / f"data/wide_{k}.csv", index=False)

    # descriptives, differences, betweenness
    D, DF, BW = [], [], []
    for k, v in wide.items():
        cond = "baseline" if k.endswith("base") else "finetuned"
        D += desc_rows(k, cond, v)
        DF += diff_rows(k, cond, v)
        BW += between_rows(k, cond, v)
    pd.DataFrame(D).to_csv(out / "tables/descriptives_by_dataset.csv", index=False)
    pd.DataFrame(DF).to_csv(out / "tables/word_differences_by_dataset.csv", index=False)
    pd.DataFrame(BW).to_csv(out / "tables/betweenness_by_dataset.csv", index=False)

    # ANOVA inputs: sA (per condition) and sAB (common)
    def sa_input(v, axis):
        return v[["trial"] + [f"{w}_{axis}" for w in WORDS]].rename(columns=lambda c: c.replace(f"_{axis}", ""))

    for k, v in wide.items():
        for a in "xy":
            sa_input(v, a).to_csv(out / f"data/anova_input_sA_{k}_{a}.csv", index=False)
    for pref in ("orig", "relaxed"):
        vb, vf = wide[f"{pref}_common_base"], wide[f"{pref}_common_ft"]
        assert (vb.trial.to_numpy() == vf.trial.to_numpy()).all()
        for a in "xy":
            t = pd.DataFrame({"trial": vb.trial.to_numpy()})
            for cond, v in (("before", vb), ("after", vf)):
                for w in WORDS:
                    t[f"{cond}_{w}"] = v[f"{w}_{a}"].to_numpy()
            t.to_csv(out / f"data/anova_input_sAB_{pref}_common_{a}.csv", index=False)

    # paired t-tests on difference changes (common trials)
    pc = pd.concat([paired_changes(f"{pref}_common", wide[f"{pref}_common_base"].reset_index(drop=True),
                                   wide[f"{pref}_common_ft"].reset_index(drop=True))
                    for pref in ("orig", "relaxed")])
    pc.to_csv(out / "tables/paired_diff_change.csv", index=False)

    (out / "data/consistency_checks.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(json.dumps(checks, indent=2, ensure_ascii=False))
    print(pd.DataFrame(cnt).T.to_string())
    print(pd.DataFrame(D).query("axis in ['x','y']").round(2).to_string(index=False))
    print(pd.DataFrame(BW).round(3)[["dataset", "axis", "n", "n_strictly_between", "n_on_boundary",
                                     "n_ends_equal_middle_differs", "n_outside", "n_exact_midpoint"]].to_string(index=False))
    print(pc.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
