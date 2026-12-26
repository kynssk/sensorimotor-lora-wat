"""Merged supplementary tables (CSV) built from saved results only (no new tests).

Body tables:  tables/tableS01-S12_*.csv. Electronic-appendix tables: tables/e_appendix/tableE*_*.csv.
Seed summaries: mean and SD (ddof=1) over the confirmatory seeds s2-s5; s1 (exploratory) is reported in its own
column and never pooled; Baseline = shared iteration-0 model. Every table carries a `source` column.
"""

import json

from supp_style import (ALL_SEEDS, CONDITIONS, CONTRASTS, DATA_DIR, EXP, OWN_PROMPT, P2A, P2B, ROOT, SEEDS, SM11,
                        SM4, SUPP, TAB_DIR, rel)

import numpy as np
import pandas as pd
import yaml

E_DIR = TAB_DIR / "e_appendix"
P1B2 = ROOT / "phase1b2"
OI = SUPP / "analysis"


def msd(v):
    v = pd.Series(v, dtype=float).dropna()
    return (v.mean() if len(v) else np.nan), (v.std(ddof=1) if len(v) > 1 else np.nan), len(v)


def save(df, name, sub=None):
    d = E_DIR if sub == "e" else TAB_DIR
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / f"{name}.csv", index=False, float_format="%.6f")
    return len(df)


def t01():
    casc = pd.read_csv(P1B2 / "tables/exclusion_cascade.csv")
    rows = [dict(step=f"cascade: {r.stage}", n_words=int(r.n), change=int(r.delta),
                 source=rel(P1B2 / "tables/exclusion_cascade.csv")) for r in casc.itertuples()]
    der = pd.read_csv(OI / "oi01_clean_pool/oi01_derivation_steps.csv")
    ncol = [c for c in der.columns if c.startswith("n")][0]
    for r in der.itertuples():
        rows.append(dict(step=f"leak audit: {getattr(r, der.columns[0])}", n_words=getattr(r, ncol), change=np.nan,
                         source=rel(OI / "oi01_clean_pool/oi01_derivation_steps.csv")))
    for split, n in (("Train", 2000), ("Valid", 200), ("Test", 200)):
        rows.append(dict(step=f"final split: {split}", n_words=n, change=np.nan,
                         source=rel(P2A / "data/splits") + f"/{split.lower()}.csv"))
    return save(pd.DataFrame(rows), "tableS01_word_pool_derivation")


def t02():
    d = pd.read_csv(DATA_DIR / "figS01_dim_selection.csv").head(10)
    return save(d, "tableS02_dimension_selection_top10")


def t03():
    # Release-candidate copy: scaling parameters are retained as study aggregates.
    scaling_path = P2A / "data/splits/scaling_params.json"
    if not scaling_path.exists():
        existing = TAB_DIR / "tableS03_indicators_scaling.csv"
        if existing.exists():
            return len(pd.read_csv(existing))
        raise FileNotFoundError("scaling_params.json absent and tableS03 is absent")
    desc = pd.read_csv(OI / "oi04_corr19/corr19_descriptives_missing.csv")
    sp = json.loads(scaling_path.read_text())["params"]
    col = {"AoA": "aoa_kuperman", "Prevalence": "prevalence_brys", "LDT_RT": "ldt_rt_elp", "LDT_ACC": "ldt_acc_elp",
           "Zipf": "zipf_subtlex", "NLett": "nlett", "PhonN": "phon_n", "NMorph": "nmorph"}
    rows = []
    for r in desc.itertuples():
        name = r.indicator
        grp = "Lancaster" if name in SM11 else ("Control A" if name in list(col)[:4] else "Control B")
        p = sp.get(col.get(name, ""), {})
        rows.append(dict(group=grp, indicator=name, in_sm_reduced=name in SM4, source_column=col.get(name, name),
                         training_target=("original mean, 2 decimals" if grp == "Lancaster" else
                                          "Train-fitted log1p (if set) -> clip [q01, q99] -> 0-5 -> 2 decimals"),
                         log1p=p.get("log1p", np.nan), q01=p.get("q01", np.nan), q99=p.get("q99", np.nan),
                         **{k: getattr(r, k) for k in desc.columns if k not in ("indicator", "group")},
                         source=f"{rel(OI / 'oi04_corr19/corr19_descriptives_missing.csv')}; "
                                f"{rel(P2A / 'data/splits/scaling_params.json')}"))
    return save(pd.DataFrame(rows), "tableS03_indicators_scaling")


def t04():
    cfg = yaml.safe_load((P2A / "configs/phase2a.yaml").read_text())
    exp = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
    seeds = json.loads((P2B / "data/random_seeds.json").read_text())
    L = cfg["lora"]
    audit = "manuscript_audit/lora_adapter_audit_ja.md (archive root)"
    rows = [
        ("model", "repository", exp["model"]["repo_id"], "configs/experiment.yaml"),
        ("model", "revision", exp["model"]["revision"], "configs/experiment.yaml"),
        ("LoRA", "layers", "last 16 of 34 decoder layers (indices 18-33)", audit),
        ("LoRA", "modules", "q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj", audit),
        ("LoRA", "rank / scale / dropout", f"{L['lora_parameters']['rank']} / {L['lora_parameters']['scale']} / "
                                           f"{L['lora_parameters']['dropout']}", "phase2a/configs/phase2a.yaml"),
        ("LoRA", "saved adapter keys", "224 (16 layers x 7 modules x lora_a/lora_b), float32", audit),
        ("LoRA", "trainable parameters", "7,012,352 (0.1517% of 4,622,627,328)", audit),
        ("training", "optimizer / learning rate / schedule", f"Adam (MLX defaults) / {L['learning_rate']} / constant",
         "phase2a/configs/phase2a.yaml"),
        ("training", "batch size / iterations / epochs", f"{L['batch_size']} / {L['iters']} / 3",
         "phase2a/configs/phase2a.yaml"),
        ("training", "max sequence length / prompt masking", f"{L['max_seq_length']} / {L['mask_prompt']}",
         "phase2a/configs/phase2a.yaml"),
        ("training", "saved checkpoints", ", ".join(map(str, L["checkpoints"])), "phase2a/configs/phase2a.yaml"),
        ("training", "validation loss at", ", ".join(map(str, L["val_loss_at"])), "phase2a/configs/phase2a.yaml"),
        ("evaluation", "rating generation", "greedy (temperature 0), max_tokens 200", "phase2a/configs/phase2a.yaml"),
        ("evaluation", "WAT generation", "120 trials, temperature 1.0, max_tokens 100", "configs/wat_main.yaml"),
        ("evaluation", "IF generation", "80 items, temperature 1.0, max_tokens 100", "phase2a/configs/phase2a.yaml"),
        ("evaluation", "Valid / Test iterations", f"{cfg['evaluation']['valid_iterations']} / "
                                                  f"{cfg['evaluation']['test_iterations']}",
         "phase2a/configs/phase2a.yaml"),
    ]
    rows += [("seed s1 (exploratory)", k, v, "phase2b/data/random_seeds.json") for k, v in seeds["s1_historical"].items()]
    for s, d in seeds["derived"].items():
        rows += [(f"seed {s} (confirmatory)", k, v, "phase2b/data/random_seeds.json") for k, v in d.items()]
    rows += [("shared stream", k, v, "phase2b/data/random_seeds.json") for k, v in seeds["shared_streams_unchanged"].items()]
    return save(pd.DataFrame(rows, columns=["block", "item", "value", "source"]), "tableS04_training_setup_seeds")


def t05():
    src = P2A / "data/tokens/token_summary_by_condition.csv"
    d = pd.read_csv(src)
    d["source"] = rel(src)
    return save(d, "tableS05_tokens_by_condition")


def metrics(seed):
    return pd.read_csv((P2A if seed == "s1" else P2B) / f"analysis/{seed}/rating/metrics_summary.csv")


def t06():
    q = ["mean_dim_pearson", "mean_dim_spearman", "mae", "rmse", "const_mae", "n_dims_corr_undefined"]
    rows = []
    base = metrics("s1")
    for c in CONDITIONS:
        vals = {}
        for s in ALL_SEEDS:
            m = metrics(s)
            r = m[(m.model == c) & (m.prompt == OWN_PROMPT[c]) & (m["items"] == "test") & (m.subset == "own") &
                  (m.target == "true") & (m.iteration == 1500)]
            assert len(r) == 1
            vals[s] = r.iloc[0]
        b = base[(base.model == "baseline") & (base.prompt == OWN_PROMPT[c]) & (base["items"] == "test") &
                 (base.subset == "own") & (base.target == "true")].iloc[0]
        for k in q:
            mean, sd, n = msd([vals[s][k] for s in SEEDS])
            rows.append(dict(condition=c, prompt=OWN_PROMPT[c], metric=k, mean_s2_s5=mean, sd_s2_s5=sd, n_seeds=n,
                             **{f"value_{s}": vals[s][k] for s in SEEDS}, value_s1_exploratory=vals["s1"][k],
                             baseline=b[k], source="phase2b/analysis/s*/rating/metrics_summary.csv; "
                                                   "phase2a/analysis/s1/rating/metrics_summary.csv (s1, Baseline)"))
    return save(pd.DataFrame(rows), "tableS06_rating_performance_test_it1500")


def t07():
    v = pd.read_csv(DATA_DIR / "figS05_per_dim_seed_values.csv")
    b = pd.read_csv(DATA_DIR / "figS05_baseline_per_dim.csv")
    rows = []
    for (c, d), part in v.groupby(["condition", "dim"]):
        mean, sd, n = msd(part[part.seed.isin(SEEDS)].value)
        bv = b[(b.prompt == OWN_PROMPT[c]) & (b.dim == d)].baseline_pearson.iloc[0]
        s1 = part[part.seed == "s1"].value.iloc[0]
        rows.append(dict(condition=c, dimension=d, mean_s2_s5=mean, sd_s2_s5=sd, n_defined_s2_s5=n,
                         s1_exploratory=s1, baseline=bv,
                         note="undefined: constant prediction in all seeds" if n == 0 else "",
                         source="phase2b/analysis/s*/rating/metrics_per_dim.csv; "
                                "phase2a/analysis/s1/rating/metrics_per_dim.csv"))
    d = pd.DataFrame(rows)
    d["condition"] = pd.Categorical(d.condition, CONDITIONS)
    return save(d.sort_values(["condition", "dimension"]), "tableS07_per_dimension_r_test_it1500")


def t08():
    words = pd.read_csv(EXP / "wat_words.csv")
    lc = pd.read_csv(EXP / "wat_learning_curves.csv")
    pw = pd.read_csv(EXP / "wat_pairwise.csv")
    sp = pd.read_csv(EXP / "wat_spatial.csv")
    rel_ = pd.read_csv(EXP / "wat_relative.csv")
    specs = []
    for w in ("Joy", "Surprise", "Sadness"):
        for ax in ("x", "y"):
            part = words[(words.word == w) & (words.axis == ax)].rename(columns={"mean": "v"})
            specs.append((f"{w} mean {ax}", part, "v", "wat_words.csv"))
    specs += [("Joy - Sadness y", lc, "JoySad_y", "wat_learning_curves.csv"),
              ("Joy - Surprise y", lc, "JoySur_y", "wat_learning_curves.csv"),
              ("distance Joy-Sadness", pw, "euclid_JoySad_mean", "wat_pairwise.csv"),
              ("distance Joy-Surprise", pw, "euclid_JoySur_mean", "wat_pairwise.csv"),
              ("distance Surprise-Sadness", pw, "euclid_SurSad_mean", "wat_pairwise.csv"),
              ("mean pairwise distance", sp, "mean_pairwise_euclid", "wat_spatial.csv"),
              ("R_y from mean coordinates (threshold 0.01)", rel_[np.isclose(rel_.threshold, 0.01)],
               "R_y_from_mean_coords", "wat_relative.csv"),
              ("R_y trial median (threshold 0.01)", rel_[np.isclose(rel_.threshold, 0.01)], "R_y_trial_median",
               "wat_relative.csv"),
              ("proportion undefined R_y (threshold 0.01)", rel_[np.isclose(rel_.threshold, 0.01)],
               "prop_undefined_Ry", "wat_relative.csv")]
    rows = []
    for name, df, col, src in specs:
        df = df[df.criterion == "relaxed"]
        b = df[(df.model == "baseline") & (df.iteration == 0)][col]
        assert b.round(10).nunique() == 1, name
        for c in CONDITIONS:
            part = df[(df.model == c) & (df.iteration == 1500)].set_index("seed")[col]
            mean, sd, n = msd(part.reindex(SEEDS))
            rows.append(dict(quantity=name, condition=c, mean_s2_s5=mean, sd_s2_s5=sd, n_seeds=n,
                             s1_exploratory=part.get("s1", np.nan), baseline=float(b.iloc[0]),
                             source=f"phase2b/analysis/experimental/{src} (relaxed, iteration 1500)"))
    return save(pd.DataFrame(rows), "tableS08_wat_descriptives_it1500")


def t09():
    out = []
    for seed_set, f in (("confirmatory s2-s5 (primary)", "tests_confirmatory_s2_s5.csv"),
                        ("all s1-s5 (supplementary)", "tests_all_s1_s5.csv")):
        t = pd.read_csv(EXP / f)
        t.insert(0, "seed_set", seed_set)
        t["source"] = rel(EXP / f)
        out.append(t[["seed_set", "contrast", "n", "mean", "sd", "ci_low", "ci_high", "t", "df", "p", "dz",
                      "n_positive", "n_negative", "holm_p", "family_size", "source"]])
    return save(pd.concat(out), "tableS09_planned_contrasts")


def t10():
    out = []
    for seed_set, name in (("confirmatory_s2_s5", "figS10a_sensitivity_s2_s5"),
                           ("all_s1_s5", "figS10b_sensitivity_s1_s5")):
        e = pd.read_csv(DATA_DIR / f"{name}_estimates.csv")
        sd = pd.read_csv(DATA_DIR / f"{name}_seed_differences.csv")
        extra = []
        for r in e.itertuples():
            t = pd.read_csv(ROOT / r.test_source if not str(r.test_source).startswith("/") else r.test_source)
            t = t[t.contrast == r.contrast].iloc[0]
            ss = sd[(sd.criterion == r.criterion) & (sd.trial_set == r.trial_set) & (sd.contrast == r.contrast)]
            extra.append(dict(t=t.t, df=t.df, dz=t.dz, n_positive=t.n_positive,
                              min_trials_per_seed=int(ss.min_trials.min()),
                              trials_per_seed="; ".join(f"{s.seed}:{int(s.min_trials)}" for s in ss.itertuples())))
        e = pd.concat([e, pd.DataFrame(extra)], axis=1)
        e.insert(0, "seed_set", seed_set)
        e["holm_note"] = np.where(e.trial_set == "pairwise",
                                  "Holm over 4 contrasts added at the manuscript stage (supplementary correction)",
                                  "saved Holm p (4 contrasts)")
        out.append(e)
    d = pd.concat(out)
    d = d[["seed_set", "criterion", "trial_set", "contrast", "n", "mean", "ci_low", "ci_high", "t", "df", "dz",
           "n_positive", "p", "holm_p", "holm_note", "min_trials_per_seed", "trials_per_seed", "test_source",
           "holm_source"]]
    return save(d, "tableS10_sensitivity_analyses")


def t11(it=1500, sub=None, name="tableS11_wat_valid_trials_it1500"):
    v = pd.read_csv(EXP / "wat_validity.csv")
    v = v[(v.iteration == it) | (v.model == "baseline")] if it is not None else v
    v = v.assign(stage=np.where(v.seed == "s1", "exploratory", "confirmatory"), source=rel(EXP / "wat_validity.csv"))
    wide = v.pivot_table(index=["seed", "stage", "model", "iteration", "n_trials"], columns="criterion",
                         values="n_valid").reset_index()
    wide = wide[["seed", "stage", "model", "iteration", "n_trials", "relaxed", "normal", "strict"]]
    wide["source"] = rel(EXP / "wat_validity.csv")
    return save(wide, name, sub)


def t12():
    rows = []
    for c in ["baseline"] + CONDITIONS:
        vals = {}
        for s in ALL_SEEDS:
            p = (P2A if s == "s1" else P2B) / f"analysis/{s}/if/summary.csv"
            d = pd.read_csv(p)
            d = d[(d.model == c) & (d.iteration == (0 if c == "baseline" else 1500))]
            if len(d):
                vals[s] = d.set_index("type")
        for typ in sorted(next(iter(vals.values())).index):
            for k in ("relaxed_correct", "strict_correct", "format_ok"):
                if c == "baseline":
                    bv = [vals[s].loc[typ, k] for s in vals]
                    rows.append(dict(condition=c, item_type=typ, metric=k, mean_s2_s5=np.nan, sd_s2_s5=np.nan,
                                     s1_exploratory=np.nan, baseline=bv[0],
                                     baseline_identical_across_seed_files=len(set(np.round(bv, 10))) == 1,
                                     n_items=int(vals[next(iter(vals))].loc[typ, "n"]),
                                     source="phase*/analysis/s*/if/summary.csv (iteration 0)"))
                    continue
                mean, sd, n = msd([vals[s].loc[typ, k] for s in SEEDS])
                rows.append(dict(condition=c, item_type=typ, metric=k, mean_s2_s5=mean, sd_s2_s5=sd,
                                 s1_exploratory=vals["s1"].loc[typ, k], baseline=np.nan,
                                 baseline_identical_across_seed_files=np.nan, n_items=int(vals["s2"].loc[typ, "n"]),
                                 source="phase2b/analysis/s*/if/summary.csv; phase2a/analysis/s1/if/summary.csv"))
    return save(pd.DataFrame(rows), "tableS12_if_accuracy_by_type_it1500")


def e_tables():
    src = P2A / "prompts/if_task/items.jsonl"
    items = [json.loads(l) for l in open(src)]
    d = pd.DataFrame([dict(item=i + 1, type=it["type"], prompt=it["prompt"],
                           answer=json.dumps(it.get("answer"), ensure_ascii=False),
                           source=rel(src)) for i, it in enumerate(items)])
    assert len(d) == 80
    n1 = save(d, "tableE01_if_items_80", "e")
    n2 = t11(None, "e", "tableE02_wat_valid_trials_all_iterations")
    return n1, n2


def main():
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    counts = {f.__name__: f() for f in (t01, t02, t03, t04, t05, t06, t07, t08, t09, t10, t11, t12)}
    counts["e_tables"] = e_tables()
    print(counts)


if __name__ == "__main__":
    main()
