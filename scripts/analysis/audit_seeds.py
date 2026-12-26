"""Re-read Phase 2B seed artifacts and fail if an invariant is broken. CPU only."""

import json
from pathlib import Path

import pandas as pd

from p2b_common import (CONDITIONS, DATA, NEW_SEEDS, P2A, ROOT, SM11, SM4, common, dumpj, load_cfg, seed_rngs)
from prepare_data import multiset_equal

PAD_TO = 32


def padded_width(max_len, max_seq):
    return min(1 + PAD_TO * ((max_len + PAD_TO - 1) // PAD_TO), max_seq)


def words_in_jsonl(path):
    out = []
    for line in open(path):
        content = json.loads(line)["messages"][0]["content"]
        # Training prompts place the word between blank lines.
        parts = content.split("\n\n")
        out.append(parts[2] if len(parts) > 2 else None)
    return out


def main():
    cfg = load_cfg()
    p2a_cfg_lora = json.loads(json.dumps(__import__("yaml").safe_load(
        (P2A / "configs/phase2a.yaml").read_text())["lora"]))
    if cfg["lora"] != p2a_cfg_lora:
        raise SystemExit(f"phase2b lora block differs from phase2a: not allowed")
    if cfg["conditions"] != __import__("yaml").safe_load((P2A / "configs/phase2a.yaml").read_text())["conditions"]:
        raise SystemExit("condition prompts or dimensions differ from Phase 2A")
    if cfg["evaluation"] != __import__("yaml").safe_load((P2A / "configs/phase2a.yaml").read_text())["evaluation"]:
        raise SystemExit("evaluation plan differs from Phase 2A")

    report = {"created_at_utc": common.now_utc(), "seeds": {}}
    splits = {s: pd.read_csv(DATA / f"splits/{s}.csv", keep_default_na=False, na_values=[""])
              for s in ("train", "valid", "test")}
    for s, n in (("train", 2000), ("valid", 200), ("test", 200)):
        if len(splits[s]) != n:
            raise SystemExit(f"{s} has {len(splits[s])} rows, expected {n}")
        src = common.sha256_file(P2A / "data/splits" / f"{s}.csv")
        dst = common.sha256_file(DATA / "splits" / f"{s}.csv")
        if src != dst:
            raise SystemExit(f"{s}.csv is not byte-identical to Phase 2A")
    keys = {s: set(splits[s].word.str.casefold()) for s in splits}
    if keys["train"] & keys["valid"] or keys["train"] & keys["test"] or keys["valid"] & keys["test"]:
        raise SystemExit("split overlap")
    scale_src = common.sha256_file(P2A / "data/splits/scaling_params.json")
    if scale_src != common.sha256_file(DATA / "splits/scaling_params.json"):
        raise SystemExit("scaling_params.json differs from Phase 2A (scaling must not be re-estimated)")
    wat = pd.read_csv(ROOT / "configs/wat_word_family.csv", dtype=str)
    excl = set(wat.loc[wat.decision == "exclude", "word"].str.casefold())
    hit = sorted(excl & set().union(*keys.values()))
    if hit:
        raise SystemExit(f"WAT-family words in splits: {hit}")

    tok = pd.read_csv(P2A / "data/tokens/token_counts_per_example.csv")
    if tok.duplicated(["condition", "word"]).any():
        raise SystemExit("Phase 2A token table is not one row per word")
    prompt_tok = {(r.condition, r.word): int(r.prompt_tokens) for r in tok.itertuples()}
    answer_tok = tok.groupby("condition").answer_tokens.agg(["min", "max", "nunique"])
    if (answer_tok["nunique"] != 1).any():
        raise SystemExit("Phase 2A answer token counts are not constant within a condition; "
                         "the batch-length shortcut is unsafe")
    answer_const = tok.groupby("condition").answer_tokens.min().astype(int).to_dict()
    for cond in ("sm_full", "shuffled_full"):
        a = tok[tok.condition == "sm_full"].set_index("word").prompt_tokens
        b = tok[tok.condition == cond].set_index("word").prompt_tokens
        if not a.equals(b.reindex(a.index)):
            raise SystemExit(f"prompt tokens differ between sm_full and {cond}")

    s1_order = pd.read_csv(P2A / "data/order/presentation_order_s1.csv").word.tolist()
    s1_probe_pos = pd.read_csv(P2A / "data/eval_items/recall_probe_s1.csv").position.astype(int).tolist()
    orders = {"s1": s1_order}
    max_seq = cfg["lora"]["max_seq_length"]

    # Spot-check the token shortcut on one shuffled file with the real tokenizer.
    from transformers import AutoTokenizer
    ecfg = common.load_experiment_config(cfg["experiment_config"])
    tokenizer = AutoTokenizer.from_pretrained(
        common.resolve_model_path(ecfg["model"]["repo_id"], ecfg["model"]["revision"]), local_files_only=True)

    for seed_id in NEW_SEEDS:
        rng = seed_rngs(seed_id)
        if rng != cfg["training_seeds"][seed_id]:
            raise SystemExit(f"{seed_id} yaml seeds drifted from the derivation rule")
        order = pd.read_csv(DATA / f"order/presentation_order_{seed_id}.csv")
        sched = pd.read_csv(DATA / f"order/batch_schedule_{seed_id}.csv")
        if len(order) != 2000 or order.word.nunique() != 2000:
            raise SystemExit(f"{seed_id} order is not a permutation of 2000 words")
        if set(order.word) != set(splits["train"].word):
            raise SystemExit(f"{seed_id} order word set != train")
        if order.word.tolist() == s1_order:
            raise SystemExit(f"{seed_id} presentation order accidentally equals s1")
        if order.word.tolist() != order.word.tolist():
            pass
        letters = order.word.str.len().tolist()
        if letters == sorted(letters) or order.word.tolist() == sorted(order.word.tolist()):
            raise SystemExit(f"{seed_id} order is sorted; length sorting is forbidden")
        e1 = sched.loc[sched.epoch == 1, "words"].tolist()
        e2 = sched.loc[sched.epoch == 2, "words"].tolist()
        e3 = sched.loc[sched.epoch == 3, "words"].tolist()
        if not (e1 == e2 == e3) or len(sched) != 1500:
            raise SystemExit(f"{seed_id} epochs are not three copies of one order")
        from collections import Counter
        counts = Counter(w for cell in sched.words for w in cell.split("|"))
        if set(counts) != set(order.word) or any(v != 3 for v in counts.values()):
            raise SystemExit(f"{seed_id} words are not shown exactly 3 times")
        # Batches of 4 follow the order.
        flat = [w for cell in e1 for w in cell.split("|")]
        if flat != order.word.tolist():
            raise SystemExit(f"{seed_id} epoch-1 batches are not the presentation order")

        mapping = pd.read_csv(DATA / f"shuffle/shuffle_mapping_{seed_id}.csv")
        checks = json.loads((DATA / f"shuffle/shuffle_checks_{seed_id}.json").read_text())
        if not checks["no_fixed_points"] or not checks["all_checkpoints_multiset_equal"]:
            raise SystemExit(f"{seed_id} shuffle audit file failed")
        true_m = mapping[[f"{d}_true" for d in SM11]].to_numpy(float)
        asg_m = mapping[[f"{d}_assigned" for d in SM11]].to_numpy(float)
        mid_equal = bool(multiset_equal(true_m[:600], asg_m[:600]))
        if mid_equal != bool(checks["mid_block_150_multiset_equal_11d"]):
            raise SystemExit(f"{seed_id} mid-block flag {checks['mid_block_150_multiset_equal_11d']} "
                             f"!= recomputed {mid_equal}")
        if not multiset_equal(true_m[:400], asg_m[:400]) or not multiset_equal(true_m[:2000], asg_m[:2000]):
            raise SystemExit(f"{seed_id} checkpoint exposure multisets are not equal")
        if mapping.source_word.eq(mapping.word).any():
            raise SystemExit(f"{seed_id} has an identity shuffle assignment")
        ref_words = None
        same = {}
        for cond in CONDITIONS:
            w = words_in_jsonl(DATA / f"lora/{seed_id}/{cond}/train.jsonl")
            if w != order.word.tolist():
                raise SystemExit(f"{seed_id} {cond} train.jsonl order != presentation order")
            same[cond] = True
            ref_words = w
            valid_sha = common.sha256_file(DATA / f"lora/{seed_id}/{cond}/valid.jsonl")
            p2a_sha = common.sha256_file(P2A / f"data/lora/s1/{cond}/valid.jsonl")
            if valid_sha != p2a_sha:
                raise SystemExit(f"{seed_id} {cond} valid.jsonl != Phase 2A s1 valid.jsonl")
        # Shuffled answers are the column subset of one mapping.
        full_lines = [json.loads(l)["messages"][1]["content"]
                      for l in open(DATA / f"lora/{seed_id}/shuffled_full/train.jsonl")]
        red_lines = [json.loads(l)["messages"][1]["content"]
                     for l in open(DATA / f"lora/{seed_id}/shuffled_reduced/train.jsonl")]
        for i, (full, red) in enumerate(zip(full_lines, red_lines)):
            got = dict(line.split(": ") for line in full.splitlines())
            expect = {d: f"{mapping.loc[i, d + '_assigned']:.2f}" for d in SM11}
            if got != expect:
                raise SystemExit(f"{seed_id} shuffled_full answer mismatch at {i}")
            got4 = dict(line.split(": ") for line in red.splitlines())
            if got4 != {d: expect[d] for d in SM4}:
                raise SystemExit(f"{seed_id} shuffled_reduced is not the 4-d subset at {i}")

        probe = pd.read_csv(DATA / f"eval_items/recall_probe_{seed_id}.csv")
        if probe.position.astype(int).tolist() != s1_probe_pos:
            raise SystemExit(f"{seed_id} recall positions differ from the shared probe seed's positions")
        if probe.word.tolist() == pd.read_csv(P2A / "data/eval_items/recall_probe_s1.csv").word.tolist():
            raise SystemExit(f"{seed_id} recall words unexpectedly equal s1 (order should differ)")

        # Batch padding from Phase 2A per-word prompt tokens + constant answer tokens.
        width_max = {}
        for cond in CONDITIONS:
            totals = [prompt_tok[(cond, w)] + answer_const[cond] for w in order.word]
            widths = []
            for s in range(0, len(totals), 4):
                widths.append(padded_width(max(totals[s:s + 4]), max_seq))
            if max(totals) > max_seq or max(widths) > max_seq:
                raise SystemExit(f"{seed_id} {cond} exceeds max_seq_length")
            width_max[cond] = int(max(widths))
        # Tokenizer spot check: 3 shuffled positions, estimated total vs actual.
        spot = []
        path = DATA / f"lora/{seed_id}/shuffled_reduced/train.jsonl"
        lines = path.read_text().splitlines()
        for pos in (0, 999, 1999):
            msgs = json.loads(lines[pos])["messages"]
            full = tokenizer.apply_chat_template(msgs, return_dict=False)
            pre = tokenizer.apply_chat_template(msgs[:-1], add_generation_prompt=True, return_dict=False)
            word = order.word.iloc[pos]
            est = prompt_tok[("shuffled_reduced", word)] + answer_const["shuffled_reduced"]
            actual_total = len(full)
            actual_answer = len(full) - len(pre)
            ok = actual_total == est and actual_answer == answer_const["shuffled_reduced"]
            spot.append({"position": pos, "word": word, "estimated_total": est,
                         "actual_total": actual_total, "actual_answer": actual_answer, "match": ok})
            if not ok:
                raise SystemExit(f"token shortcut failed {seed_id} pos {pos}: {spot[-1]}")
        orders[seed_id] = order.word.tolist()
        report["seeds"][seed_id] = {
            "rng": rng, "n_order": len(order), "epochs_identical": True, "uses_per_word": 3,
            "same_order_all_conditions": same, "shuffle": checks,
            "valid_jsonl_matches_phase2a_s1": True, "batch_padded_width_max": width_max,
            "token_spotcheck": spot, "recall_positions_match_s1": True,
            "distinct_from_s1_order": True,
        }
        print(f"audit ok {seed_id} pad_max={width_max}", flush=True)

    # New seeds must also differ from each other.
    seqs = [tuple(orders[s]) for s in NEW_SEEDS]
    if len(set(seqs)) != len(seqs):
        raise SystemExit("two new seeds share a presentation order")
    values = [v for s in NEW_SEEDS for v in seed_rngs(s).values()]
    historical = list(seed_rngs("s1").values()) + list(cfg["seeds"].values())
    if len(values) != len(set(values)) or set(values) & set(historical):
        raise SystemExit(f"derived RNG values collide: {values}")

    prompts = {}
    for cond in CONDITIONS:
        rel = cfg["conditions"][cond]["prompt"]
        prompts[cond] = common.sha256_file(ROOT / rel)
        other = ROOT / "phase1b2/prompts" / Path(rel).name
        if common.sha256_file(ROOT / rel) != common.sha256_file(other):
            raise SystemExit(f"{rel} != phase1b2 copy")
    wat_a = common.sha256_file(ROOT / "prompts/wat_original.txt")
    wat_b = common.sha256_file(P2A / "prompts/wat_original.txt")
    report["prompts_sha256"] = prompts
    report["wat_prompt_repo_equals_phase2a_copy"] = wat_a == wat_b
    report["old_prompt_sha256"] = common.sha256_file(ROOT / "prompts/rating_v1.txt")
    report["wat_plan_sha256"] = common.sha256_file(ROOT / cfg["evaluation"]["wat_plan_file"])
    report["if_items_sha256"] = common.sha256_file(P2A / "prompts/if_task/items.jsonl")
    report["scaling_identical_to_phase2a"] = True
    report["splits_identical_to_phase2a"] = True
    report["derived_values_no_collision"] = True
    if wat_a != wat_b:
        raise SystemExit("WAT prompt copies differ")
    dumpj(report, DATA / "audit/seed_audit.json")
    print("audit_seeds passed")


if __name__ == "__main__":
    main()
