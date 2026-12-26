"""Phase 2A data finalisation (CPU only; no model weights are loaded).

  python phase2a/scripts/prepare_data.py [--seed-id s1]

Steps
  1. Leak audit of the Phase 1B.2 Valid/Test against every word set used for word-level design decisions,
     prior LoRA training or model selection. Flagged Valid/Test words are replaced by words drawn from the
     clean, never-used part of the common pool (Train is kept unchanged).
  2. WAT target / morphological-family check on all final splits.
  3. Control A/B scaling re-estimated from Train (must equal the Phase 1B.2 parameters) and applied to all splits.
  4. Presentation order (seeded random permutation), 400-word blocks, batches of 4 (identical for all conditions).
  5. Block-wise derangement of the 11-d Lancaster vectors (shared by Shuffled full / Shuffled reduced) + checks.
  6. Chat JSONL per condition (train in presentation order, valid), eval item tables, recall probe.
  7. Token audit with the model tokenizer (prompt / answer / loss tokens per example and per batch).
Outputs: phase2a/data/...
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from p2a_common import (DATA, P2A, ROOT, SM4, SM11, common, dumpj, exp_cfg, load_cfg, read_prompt)

CTRL_A_COLS = ["aoa_kuperman", "prevalence_brys", "ldt_rt_elp", "ldt_acc_elp"]
CTRL_B_COLS = ["zipf_subtlex", "nlett", "phon_n", "nmorph"]
LOG1P = {"ldt_rt_elp", "phon_n"}          # Phase 1B.2 (orth_n also, but it is not used)
CB_CANDIDATES = ["zipf_subtlex", "lg10cd_subtlex", "nlett", "old20", "orth_n", "phon_n", "nphon", "nsyll", "nmorph"]


def keys(df, col="word"):
    return set(df[col].astype(str).str.casefold())


def read_words(path, col="word"):
    return keys(pd.read_csv(ROOT / path, dtype=str, keep_default_na=False), col)


# ---------------------------------------------------------------- scaling (Phase 1B.2 method)

def fit_scaling(train, cols):
    params = {}
    for c in cols:
        x = train[c].astype(float).to_numpy()
        lg = c in LOG1P
        xt = np.log1p(np.clip(x, 0, None)) if lg else x
        q01, q99 = np.percentile(xt, [1, 99])
        params[c] = {"log1p": lg, "q01": float(q01), "q99": float(q99)}
    return params


def apply_scaling(x, p):
    xt = np.log1p(np.clip(x, 0, None)) if p["log1p"] else x
    return 5.0 * (np.clip(xt, p["q01"], p["q99"]) - p["q01"]) / (p["q99"] - p["q01"])


# ---------------------------------------------------------------- shuffle

def derangement(n, rng):
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def block_derangement(n, block, seed):
    rng = np.random.default_rng(seed)
    out = np.empty(n, dtype=int)
    for s in range(0, n, block):
        e = min(s + block, n)
        out[s:e] = s + derangement(e - s, rng)
    return out


def exposure_positions(n_words_seen, n):
    return np.arange(n_words_seen) % n


def multiset_equal(A, B):
    return bool(np.array_equal(A[np.lexsort(A.T[::-1])], B[np.lexsort(B.T[::-1])]))


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-id", default="s1")
    a = ap.parse_args()
    cfg = load_cfg()
    dcfg, seeds, tseeds = cfg["data"], cfg["seeds"], cfg["training_seeds"][a.seed_id]
    out = DATA
    for sub in ("splits", "audit", "order", "shuffle", "lora", "eval_items", "tokens"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    pool = pd.read_csv(ROOT / dcfg["pool_csv"], keep_default_na=False, na_values=[""])
    pool["key"] = pool["word"].str.casefold()
    assert pool.key.is_unique and len(pool) == 18531, len(pool)
    sp = {s: pd.read_csv(ROOT / dcfg["phase1b2_splits_dir"] / f"{s}.csv", keep_default_na=False, na_values=[""])
          for s in ("train", "valid", "test")}
    for s, d in sp.items():
        d["key"] = d["word"].str.casefold()
        assert set(d.key) <= set(pool.key), s
    assert not (set(sp["train"].key) & set(sp["valid"].key)) and not (set(sp["train"].key) & set(sp["test"].key))
    assert not (set(sp["valid"].key) & set(sp["test"].key))

    # ---------------- 1. leak audit
    matched = pd.read_csv(ROOT / "phase1a/processed/lancaster_matched_indicators.csv", dtype=str,
                          keep_default_na=False)
    p1b_train = read_words("phase1b/processed/splits/train.csv")
    m = matched[matched.key.str.casefold().isin(p1b_train) & matched.eligible.str.lower().isin(["true", "1"])]
    cb_design = set(m.loc[(m[CB_CANDIDATES].replace("", np.nan).notna()).all(axis=1), "key"].str.casefold())
    sources = {
        # name: (keys, usage, word_level_use -> excluded from Valid/Test)
        "phase1b_train": (p1b_train, "Phase 1B SM 4-d selection (CV R2/RDM), Control A/B design; Phase 1B.2 "
                          "Control B indicator design universe", True),
        "phase1b2_controlB_design_words": (cb_design, "Phase 1B.2 Control B correlations/redundancy (Phase 1B "
                                           "Train complete on all candidates)", True),
        "phase1b2_train": (keys(sp["train"]), "Phase 1B.2 SM 4-d reselection, stability, scaling fit "
                           "(= Phase 2A Train)", True),
        "pilot_train": (read_words("data/processed/splits/train.csv"), "pilot LoRA training words; Phase 1A "
                        "word-level correlations / CV regression", True),
        "pilot_train_seen_by_it200": (set(w.casefold() for w in (ROOT / "phase1a/processed/train_words_seen_by_it200.txt")
                                          .read_text().split()), "pilot words seen up to it200 (Phase 1A)", True),
        "pilot_control_shuffled_train": (read_words("data/processed/control_shuffled/splits/train_shuffled.csv"),
                                         "pilot shuffled-control LoRA training words", True),
        "pilot_valid": (read_words("data/processed/splits/valid.csv"), "pilot validation loss and checkpoint "
                        "selection (valid_ckpt50 is a subset)", True),
        "pilot_valid_ckpt50": (read_words("data/processed/splits/valid_ckpt50.csv"), "pilot checkpoint "
                               "selection by generation", True),
        "pilot_test": (read_words("data/processed/splits/test.csv"), "pilot final evaluation (not selection; "
                       "excluded conservatively)", True),
        "phase1b_valid": (read_words("phase1b/processed/splits/valid.csv"), "aggregate scaling descriptives "
                          "only", False),
        "phase1b_test": (read_words("phase1b/processed/splits/test.csv"), "aggregate scaling descriptives only",
                         False),
    }
    wat_family = pd.read_csv(ROOT / "configs/wat_word_family.csv", dtype=str)
    wat_excl = set(wat_family.loc[wat_family.decision == "exclude", "word"].str.casefold())
    sources["wat_family_excluded"] = (wat_excl, "WAT targets and morphological family (must never appear)", True)

    audit_rows = []
    for split in ("train", "valid", "test"):
        k = set(sp[split].key)
        for name, (s, usage, wl) in sources.items():
            audit_rows.append({"stage": "phase1b2_split", "split": split, "source": name, "n_source": len(s),
                               "n_overlap": len(k & s), "word_level_use": wl, "usage": usage,
                               "overlap_words": "|".join(sorted(k & s)) if split != "train" else ""})
    excluded_union = set().union(*(s for s, _, wl in sources.values() if wl)) - keys(sp["train"])
    flagged = {s: sorted(set(sp[s].key) & excluded_union) for s in ("valid", "test")}

    used_before = set(pool.key) & set().union(*(s for s, _, _ in sources.values()))
    clean = pool[~pool.key.isin(used_before | set(sp["valid"].key) | set(sp["test"].key) | set(sp["train"].key))]
    clean = clean.sort_values("word").reset_index(drop=True)
    rng = np.random.default_rng(seeds["valid_test_replacement"])
    perm = rng.permutation(len(clean))
    need_v, need_t = len(flagged["valid"]), len(flagged["test"])
    repl_v = clean.iloc[perm[:need_v]]
    repl_t = clean.iloc[perm[need_v:need_v + need_t]]

    final = {"train": sp["train"].copy()}
    for s, repl in (("valid", repl_v), ("test", repl_t)):
        kept = sp[s][~sp[s].key.isin(flagged[s])]
        new = pool[pool.key.isin(set(repl.key))]
        f = pd.concat([kept.assign(origin="phase1b2"), new.assign(origin="replacement")], ignore_index=True)
        final[s] = f.sort_values("word").reset_index(drop=True)
    final["train"]["origin"] = "phase1b2"
    for s in ("valid", "test"):
        assert len(final[s]) == dcfg[f"n_{s}"]
        k = set(final[s].key)
        for name, (src, usage, wl) in sources.items():
            ov = k & src
            audit_rows.append({"stage": "final", "split": s, "source": name, "n_source": len(src),
                               "n_overlap": len(ov), "word_level_use": wl, "usage": usage,
                               "overlap_words": "|".join(sorted(ov))})
            if wl:
                assert not ov, (s, name, ov)
    for name, (src, usage, wl) in sources.items():
        if name == "phase1b2_train":
            continue
        ov = set(final["train"].key) & src
        audit_rows.append({"stage": "final", "split": "train", "source": name, "n_source": len(src),
                           "n_overlap": len(ov), "word_level_use": wl, "usage": usage, "overlap_words": ""})
    assert not (set(final["train"].key) & wat_excl)
    ks = [set(final[s].key) for s in ("train", "valid", "test")]
    assert not (ks[0] & ks[1]) and not (ks[0] & ks[2]) and not (ks[1] & ks[2])
    pd.DataFrame(audit_rows).to_csv(out / "audit/leak_audit.csv", index=False)

    # WAT substring check (morphological relatives); reviewed-and-kept compounds are listed, not removed
    kept_rev = pd.read_csv(ROOT / "data/processed/exclusions/wat_family_reviewed_but_kept.csv", dtype=str)
    sub_hits = []
    for s, d in final.items():
        for w in d.word:
            lw = w.casefold()
            for stem in ("joy", "surpris", "sad"):
                if stem in lw:
                    sub_hits.append({"split": s, "word": w, "stem": stem,
                                     "in_exclusion_list": lw in wat_excl,
                                     "reviewed_and_kept": w in set(kept_rev.word)})
    pd.DataFrame(sub_hits, columns=["split", "word", "stem", "in_exclusion_list", "reviewed_and_kept"]).to_csv(
        out / "audit/wat_substring_check.csv", index=False)

    leak_summary = {
        "rule": "Valid/Test must not contain any word used at the word level for design decisions, prior LoRA "
                "training, or prior model selection/evaluation. Aggregate descriptives of the whole pool (missing "
                "rates, zero rates, distribution shape on 'eligible' words) and aggregate scaling descriptives of "
                "earlier Valid/Test splits are recorded but not treated as word-level use.",
        "aggregate_only_uses": [
            "Phase 1A/1B/1B.2 coverage, missing-rate, zero-rate and distribution summaries over all eligible words",
            "Phase 1B and 1B.2 scaling_results.csv rows for valid/test (means/SD/% at bounds after Train-fitted scaling)",
            "Phase 1A coverage counts for pilot valid/test",
        ],
        "flagged_phase1b2_valid": flagged["valid"],
        "flagged_phase1b2_test": flagged["test"],
        "n_replaced": {"valid": need_v, "test": need_t},
        "replacement_seed": seeds["valid_test_replacement"],
        "clean_pool_size": int(len(clean)),
        "replacements_valid": sorted(repl_v.word), "replacements_test": sorted(repl_t.word),
        "train_kept_unchanged": True,
        "wat_family_in_any_split": False,
        "wat_substring_hits": sub_hits,
    }
    dumpj(leak_summary, out / "audit/leak_audit_summary.json")
    print(f"flagged valid={need_v} test={need_t}; clean pool {len(clean)}")

    # ---------------- 3. scaling
    params = fit_scaling(final["train"], CTRL_A_COLS + CTRL_B_COLS)
    ref = json.loads((ROOT / dcfg["scaling_params_reference"]).read_text())
    for c, p in params.items():
        assert p["log1p"] == ref[c]["log1p"] and np.isclose(p["q01"], ref[c]["q01"]) and np.isclose(
            p["q99"], ref[c]["q99"]), c
    dumpj({"method": "Train-only: optional log1p -> 1st/99th percentile winsorization -> min-max to 0-5 -> 2 "
                     "decimals; applied unchanged to Valid/Test (values beyond the Train bounds clip to 0/5)",
           "identical_to_phase1b2": True, "params": params}, out / "splits/scaling_params.json")
    names = {**dict(zip(CTRL_A_COLS, cfg["conditions"]["control_a"]["dims"])),
             **dict(zip(CTRL_B_COLS, cfg["conditions"]["control_b"]["dims"]))}
    scale_rows = []
    for s, d in final.items():
        for c in CTRL_A_COLS + CTRL_B_COLS:
            v = np.round(apply_scaling(d[c].astype(float).to_numpy(), params[c]), 2)
            d[names[c]] = v
            scale_rows.append({"split": s, "indicator": c, "name": names[c], "mean": v.mean(), "sd": v.std(ddof=1),
                               "pct_0": float((v <= 0).mean()), "pct_5": float((v >= 5).mean()),
                               "n_unique": int(len(np.unique(v)))})
        for dim in SM11:
            d[f"{dim}_r2"] = np.round(d[dim].astype(float).to_numpy(), 2)
    pd.DataFrame(scale_rows).to_csv(out / "splits/scaling_summary.csv", index=False)

    # ---------------- 4. presentation order and batches
    train = final["train"].sort_values("word").reset_index(drop=True)
    order = np.random.default_rng(tseeds["presentation_order"]).permutation(len(train))
    pres = train.iloc[order].reset_index(drop=True)
    n, bs, block = len(pres), cfg["lora"]["batch_size"], dcfg["block_size"]
    pres["position"] = np.arange(n)
    pres["block"] = pres.position // block
    pres["batch_in_epoch"] = pres.position // bs
    pres["iteration_epoch1"] = pres.batch_in_epoch + 1
    pres[["position", "word", "block", "batch_in_epoch", "iteration_epoch1"]].to_csv(
        out / f"order/presentation_order_{a.seed_id}.csv", index=False)
    batches = pres.groupby("batch_in_epoch").word.apply(list)
    sched = []
    for it in range(1, cfg["lora"]["iters"] + 1):
        b = (it - 1) % (n // bs)
        sched.append({"iteration": it, "epoch": (it - 1) // (n // bs) + 1, "batch_in_epoch": b,
                      "block": b * bs // block, "words": "|".join(batches[b])})
    pd.DataFrame(sched).to_csv(out / f"order/batch_schedule_{a.seed_id}.csv", index=False)

    # ---------------- 5. shuffle
    pi = block_derangement(n, block, tseeds["shuffle_derangement"])
    R = pres[SM11].astype(float).to_numpy()
    Rs = R[pi]
    mapping = pd.DataFrame({"position": np.arange(n), "word": pres.word, "block": pres.block,
                            "source_position": pi, "source_word": pres.word.to_numpy()[pi]})
    for j, dname in enumerate(SM11):
        mapping[f"{dname}_assigned"] = Rs[:, j]
        mapping[f"{dname}_true"] = R[:, j]
    mapping.to_csv(out / f"shuffle/shuffle_mapping_{a.seed_id}.csv", index=False)
    checks = {"seed": tseeds["shuffle_derangement"], "block_size": block,
              "no_fixed_points": bool(np.all(pi != np.arange(n))),
              "source_within_same_block": bool(np.all(pi // block == np.arange(n) // block)),
              "n_words_assigned_numerically_identical_vector_11d": int(np.sum(np.all(np.isclose(R, Rs), axis=1))),
              "n_words_assigned_identical_vector_4d": int(np.sum(np.all(np.isclose(R[:, [SM11.index(d) for d in SM4]],
                                                                                      Rs[:, [SM11.index(d) for d in SM4]]), axis=1))),
              "reduced_is_column_subset_of_full": True}
    exp_rows = []
    for it in [0] + cfg["lora"]["checkpoints"]:
        idx = exposure_positions(it * bs, n)
        A, B = R[idx], Rs[idx]
        row = {"iteration": it, "words_presented": len(idx)}
        if len(idx):
            row["multiset_equal_11d"] = multiset_equal(A, B)
            row["multiset_equal_4d"] = multiset_equal(A[:, [SM11.index(d) for d in SM4]],
                                                      B[:, [SM11.index(d) for d in SM4]])
            row["max_abs_mean_diff"] = float(np.max(np.abs(A.mean(0) - B.mean(0))))
            row["max_abs_corr_diff"] = float(np.max(np.abs(np.corrcoef(A.T) - np.corrcoef(B.T))))
            row["max_abs_sorted_marginal_diff"] = float(np.max(np.abs(np.sort(A, 0) - np.sort(B, 0))))
        exp_rows.append(row)
    for k in range(n // block):
        sl = slice(k * block, (k + 1) * block)
        exp_rows.append({"iteration": f"block{k}", "words_presented": block,
                         "multiset_equal_11d": multiset_equal(R[sl], Rs[sl])})
    # a mid-block prefix is not expected to match (documentation only)
    idx = exposure_positions(600, n)
    exp_rows.append({"iteration": "150 (mid-block, not a checkpoint)", "words_presented": 600,
                     "multiset_equal_11d": multiset_equal(R[idx], Rs[idx])})
    pd.DataFrame(exp_rows).to_csv(out / "shuffle/exposure_verification.csv", index=False)
    prof = [np.corrcoef(R[i], Rs[i])[0, 1] for i in range(n) if R[i].std() > 0 and Rs[i].std() > 0]
    chance = []
    crng = np.random.default_rng(0)
    for _ in range(200):
        p = crng.permutation(n)
        chance.append(np.mean([np.corrcoef(R[i], R[p[i]])[0, 1] for i in range(n)
                               if R[i].std() > 0 and R[p[i]].std() > 0]))
    checks["profile_corr_true_vs_assigned_mean"] = float(np.mean(prof))
    checks["profile_corr_random_pairing_mean_sd"] = [float(np.mean(chance)), float(np.std(chance, ddof=1))]
    checks["all_checkpoints_multiset_equal"] = all(r.get("multiset_equal_11d", True) for r in exp_rows
                                                   if isinstance(r["iteration"], int))
    dumpj(checks, out / f"shuffle/shuffle_checks_{a.seed_id}.json")
    assert checks["no_fixed_points"] and checks["source_within_same_block"] and checks["all_checkpoints_multiset_equal"]

    # ---------------- 6. JSONL + eval items
    templates = {c: read_prompt(cfg["conditions"][c]["prompt"]) for c in cfg["conditions"]}

    def answer(row, cond, vec=None):
        dims = cfg["conditions"][cond]["dims"]
        if cond.startswith("shuffled"):
            vals = {d: vec[SM11.index(d)] for d in dims}
        else:
            vals = {d: float(row[d]) for d in dims}
        return "\n".join(f"{d}: {vals[d]:.2f}" for d in dims)

    manifest = {}
    for cond in cfg["conditions"]:
        d = out / "lora" / a.seed_id / cond
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "train.jsonl", "w") as f:
            for i, row in pres.iterrows():
                msg = common.user_messages(common.render_rating_prompt(templates[cond], row.word.upper()))
                f.write(json.dumps({"messages": msg + [{"role": "assistant", "content": answer(row, cond, Rs[i])}]})
                        + "\n")
        with open(d / "valid.jsonl", "w") as f:
            vcond = {"shuffled_full": "sm_full", "shuffled_reduced": "sm_reduced"}.get(cond, cond)
            for _, row in final["valid"].iterrows():
                msg = common.user_messages(common.render_rating_prompt(templates[cond], row.word.upper()))
                f.write(json.dumps({"messages": msg + [{"role": "assistant", "content": answer(row, vcond)}]}) + "\n")
        manifest[cond] = {p.name: common.sha256_file(p) for p in sorted(d.glob("*.jsonl"))}

    for s in ("train", "valid", "test"):
        final[s].to_csv(out / f"splits/{s}.csv", index=False)
    # recall probe: 40 Train words per block (stratified), with true and assigned (shuffled) vectors
    rrng = np.random.default_rng(seeds["recall_probe_sample"])
    probe = []
    for k in range(n // block):
        pos = np.sort(rrng.choice(np.arange(k * block, (k + 1) * block), dcfg["recall_words_per_block"],
                                  replace=False))
        probe += list(pos)
    pr = pres.iloc[probe].copy()
    for j, dname in enumerate(SM11):
        pr[f"{dname}_assigned"] = Rs[probe, j]
    pr.to_csv(out / f"eval_items/recall_probe_{a.seed_id}.csv", index=False)

    # ---------------- 7. token audit
    from transformers import AutoTokenizer
    ecfg = exp_cfg(cfg)
    tok = AutoTokenizer.from_pretrained(common.resolve_model_path(ecfg["model"]["repo_id"], ecfg["model"]["revision"]),
                                        local_files_only=True)
    tok_rows = []
    for cond in cfg["conditions"]:
        for i, l in enumerate(open(out / "lora" / a.seed_id / cond / "train.jsonl")):
            msgs = json.loads(l)["messages"]
            full = tok.apply_chat_template(msgs, return_dict=False)
            pre = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, return_dict=False)
            assert full[:len(pre)] == pre
            tok_rows.append({"condition": cond, "position": i, "word": pres.word[i], "prompt_tokens": len(pre),
                             "answer_tokens": len(full) - len(pre), "total_tokens": len(full),
                             "loss_targets_mlx": len(full) - len(pre) + 1})
    tk = pd.DataFrame(tok_rows)
    tk.to_csv(out / "tokens/token_counts_per_example.csv", index=False)
    tk["batch"] = tk.position // bs
    bt = tk.groupby(["condition", "batch"]).agg(max_len=("total_tokens", "max"), loss=("loss_targets_mlx", "sum"),
                                                 real=("total_tokens", "sum")).reset_index()
    bt["padded_len"] = 1 + 32 * ((bt.max_len + 31) // 32)
    summ = tk.groupby("condition").agg(prompt_mean=("prompt_tokens", "mean"), prompt_min=("prompt_tokens", "min"),
                                       prompt_max=("prompt_tokens", "max"), answer_mean=("answer_tokens", "mean"),
                                       answer_min=("answer_tokens", "min"), answer_max=("answer_tokens", "max"),
                                       total_mean=("total_tokens", "mean"), total_max=("total_tokens", "max"),
                                       loss_targets_per_epoch=("loss_targets_mlx", "sum"),
                                       tokens_per_epoch=("total_tokens", "sum"))
    summ = summ.join(bt.groupby("condition").agg(padded_len_mean=("padded_len", "mean"),
                                                 padded_len_max=("padded_len", "max")))
    summ = summ.reindex(list(cfg["conditions"]))
    summ.to_csv(out / "tokens/token_summary_by_condition.csv")
    assert tk.total_tokens.max() <= cfg["lora"]["max_seq_length"]
    print(summ.round(1).to_string())

    rng_doc = {"data_split": {"seed": seeds["split"], "source": "Phase 1B.2 (numpy default_rng permutation of the "
                                                                "pool sorted by word)"},
               "valid_test_replacement": seeds["valid_test_replacement"],
               "recall_probe_sample": seeds["recall_probe_sample"],
               "presentation_order": {a.seed_id: tseeds["presentation_order"]},
               "lora_init": {a.seed_id: tseeds["lora_init"]},
               "shuffle_derangement": {a.seed_id: tseeds["shuffle_derangement"]},
               "inference_rating": "greedy (temperature 0); seed 20261130 + item index recorded but unused",
               "wat_trial_order_and_sampling": "existing plan data/processed/wat_plans/main_v2.csv (plan_seed "
                                               "20261130; trial i sampled with seed 20261130 + i)",
               "instruction_following": {"items": seeds["if_task_items"], "sampling_base": seeds["if_inference_base"]}}
    dumpj(rng_doc, out / "random_seeds.json")
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.suffix in (".csv", ".jsonl", ".json"))
    dumpj({"created_at_utc": common.now_utc(), "seed_id": a.seed_id, "jsonl_sha256": manifest,
           "files_sha256": {str(p.relative_to(P2A)): common.sha256_file(p) for p in files
                            if p.name != "data_manifest.json"}},
          out / "data_manifest.json")


if __name__ == "__main__":
    main()
