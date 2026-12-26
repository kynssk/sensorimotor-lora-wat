"""Build Phase 2B seed artifacts from the frozen Phase 2A splits.

Does not re-draw words, re-select indicators, or re-estimate scaling.
Writes only under phase2b/. Refuses to replace an existing file with different bytes.

  python phase2b/scripts/prepare_seeds.py
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from p2b_common import (CONDITIONS, DATA, NEW_SEEDS, P2A, P2A2, ROOT, SM11, SM4, common, dumpj, load_cfg, seed_rngs)
from prepare_data import block_derangement, exposure_positions, multiset_equal

SHARED = [
    "splits/train.csv", "splits/valid.csv", "splits/test.csv",
    "splits/scaling_params.json", "splits/scaling_summary.csv",
    "audit/leak_audit.csv", "audit/leak_audit_summary.json", "audit/wat_substring_check.csv",
]


def write_exact(path, text):
    path = Path(path)
    if path.exists():
        old = path.read_text()
        if old != text:
            raise SystemExit(f"refusing to overwrite {path} (content differs)")
        return "unchanged"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return "created"


def copy_exact(src, dst):
    src, dst = Path(src), Path(dst)
    data = src.read_bytes()
    if dst.exists():
        if dst.read_bytes() != data:
            raise SystemExit(f"refusing to overwrite {dst} (bytes differ from {src})")
        return "unchanged"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)
    shutil.copystat(src, dst)
    return "created"


def answer(row, cond, dims_of, vec, sm_index):
    dims = dims_of[cond]
    if cond.startswith("shuffled"):
        vals = {d: vec[sm_index[d]] for d in dims}
    else:
        vals = {d: float(row[d]) for d in dims}
    return "\n".join(f"{d}: {vals[d]:.2f}" for d in dims)


def build_seed(cfg, seed_id, train, valid, templates):
    tseeds = seed_rngs(seed_id)
    yaml_seeds = cfg["training_seeds"][seed_id]
    if yaml_seeds != tseeds:
        raise SystemExit(f"{seed_id} in phase2b.yaml {yaml_seeds} != derivation {tseeds}")
    dcfg, lc = cfg["data"], cfg["lora"]
    block, bs = dcfg["block_size"], lc["batch_size"]
    n = len(train)
    order_idx = np.random.default_rng(tseeds["presentation_order"]).permutation(n)
    # Recompute immediately to confirm the stream is deterministic.
    again = np.random.default_rng(tseeds["presentation_order"]).permutation(n)
    if not np.array_equal(order_idx, again):
        raise SystemExit(f"{seed_id} presentation order is not deterministic")
    pres = train.iloc[order_idx].reset_index(drop=True)
    pres["position"] = np.arange(n)
    pres["block"] = pres.position // block
    pres["batch_in_epoch"] = pres.position // bs
    pres["iteration_epoch1"] = pres.batch_in_epoch + 1
    order_csv = pres[["position", "word", "block", "batch_in_epoch", "iteration_epoch1"]].to_csv(index=False)
    write_exact(DATA / f"order/presentation_order_{seed_id}.csv", order_csv)

    batches = pres.groupby("batch_in_epoch").word.apply(list)
    sched = []
    for it in range(1, lc["iters"] + 1):
        b = (it - 1) % (n // bs)
        sched.append({"iteration": it, "epoch": (it - 1) // (n // bs) + 1, "batch_in_epoch": int(b),
                      "block": int(b * bs // block), "words": "|".join(batches[b])})
    write_exact(DATA / f"order/batch_schedule_{seed_id}.csv", pd.DataFrame(sched).to_csv(index=False))

    pi = block_derangement(n, block, tseeds["shuffle_derangement"])
    pi2 = block_derangement(n, block, tseeds["shuffle_derangement"])
    if not np.array_equal(pi, pi2):
        raise SystemExit(f"{seed_id} derangement is not deterministic")
    R = pres[SM11].astype(float).to_numpy()
    Rs = R[pi]
    mapping = pd.DataFrame({"position": np.arange(n), "word": pres.word, "block": pres.block,
                            "source_position": pi, "source_word": pres.word.to_numpy()[pi]})
    for j, dname in enumerate(SM11):
        mapping[f"{dname}_assigned"] = Rs[:, j]
        mapping[f"{dname}_true"] = R[:, j]
    write_exact(DATA / f"shuffle/shuffle_mapping_{seed_id}.csv", mapping.to_csv(index=False))

    sm_index = {d: SM11.index(d) for d in SM11}
    checks = {"seed": tseeds["shuffle_derangement"], "block_size": block,
              "no_fixed_points": bool(np.all(pi != np.arange(n))),
              "source_word_differs": bool(np.all(mapping.source_word.to_numpy() != mapping.word.to_numpy())),
              "source_within_same_block": bool(np.all(pi // block == np.arange(n) // block)),
              "n_words_assigned_numerically_identical_vector_11d": int(np.sum(np.all(np.isclose(R, Rs), axis=1))),
              "n_words_assigned_identical_vector_4d": int(np.sum(np.all(np.isclose(
                  R[:, [sm_index[d] for d in SM4]], Rs[:, [sm_index[d] for d in SM4]]), axis=1))),
              "reduced_is_column_subset_of_full": True}
    exp_rows = []
    for it in [0] + list(lc["checkpoints"]):
        idx = exposure_positions(it * bs, n)
        row = {"iteration": it, "words_presented": int(len(idx))}
        if len(idx):
            A, B = R[idx], Rs[idx]
            row["multiset_equal_11d"] = multiset_equal(A, B)
            row["multiset_equal_4d"] = multiset_equal(A[:, [sm_index[d] for d in SM4]],
                                                      B[:, [sm_index[d] for d in SM4]])
            row["max_abs_mean_diff"] = float(np.max(np.abs(A.mean(0) - B.mean(0))))
        exp_rows.append(row)
    for k in range(n // block):
        sl = slice(k * block, (k + 1) * block)
        exp_rows.append({"iteration": f"block{k}", "words_presented": block,
                         "multiset_equal_11d": multiset_equal(R[sl], Rs[sl])})
    idx = exposure_positions(600, n)
    exp_rows.append({"iteration": "150 (mid-block, not a checkpoint)", "words_presented": 600,
                     "multiset_equal_11d": multiset_equal(R[idx], Rs[idx])})
    write_exact(DATA / f"shuffle/exposure_verification_{seed_id}.csv", pd.DataFrame(exp_rows).to_csv(index=False))
    checks["all_checkpoints_multiset_equal"] = all(
        r.get("multiset_equal_11d", True) for r in exp_rows if isinstance(r["iteration"], int))
    checks["mid_block_150_multiset_equal_11d"] = next(
        r["multiset_equal_11d"] for r in exp_rows
        if r["iteration"] == "150 (mid-block, not a checkpoint)")
    if not (checks["no_fixed_points"] and checks["source_word_differs"] and checks["source_within_same_block"]
            and checks["all_checkpoints_multiset_equal"]):
        raise SystemExit(f"{seed_id} shuffle checks failed: {checks}")
    dumpj(checks, DATA / f"shuffle/shuffle_checks_{seed_id}.json")

    dims_of = {c: cfg["conditions"][c]["dims"] for c in CONDITIONS}
    manifest = {}
    for cond in CONDITIONS:
        lines = []
        for i, row in pres.iterrows():
            msg = common.user_messages(common.render_rating_prompt(templates[cond], row.word.upper()))
            lines.append(json.dumps({"messages": msg + [{"role": "assistant", "content": answer(row, cond, dims_of, Rs[i], sm_index)}]}))
        vlines = []
        vcond = {"shuffled_full": "sm_full", "shuffled_reduced": "sm_reduced"}.get(cond, cond)
        for _, row in valid.iterrows():
            msg = common.user_messages(common.render_rating_prompt(templates[cond], row.word.upper()))
            vlines.append(json.dumps({"messages": msg + [{"role": "assistant", "content": answer(row, vcond, dims_of, None, sm_index)}]}))
        d = DATA / "lora" / seed_id / cond
        write_exact(d / "train.jsonl", "\n".join(lines) + "\n")
        write_exact(d / "valid.jsonl", "\n".join(vlines) + "\n")
        manifest[cond] = {p.name: common.sha256_file(p) for p in sorted(d.glob("*.jsonl"))}

    rrng = np.random.default_rng(cfg["seeds"]["recall_probe_sample"])
    probe = []
    for k in range(n // block):
        pos = np.sort(rrng.choice(np.arange(k * block, (k + 1) * block), dcfg["recall_words_per_block"],
                                  replace=False))
        probe.extend(int(x) for x in pos)
    pr = pres.iloc[probe].copy()
    for j, dname in enumerate(SM11):
        pr[f"{dname}_assigned"] = Rs[probe, j]
    write_exact(DATA / f"eval_items/recall_probe_{seed_id}.csv", pr.to_csv(index=False))
    return {"rng": tseeds, "jsonl_sha256": manifest, "shuffle": checks, "n_probe": len(probe)}


def install_reused_old_prompt_baseline():
    """Point at the completed Phase 2A.2 baseline (new Test × old prompt). No generation."""
    src = P2A2 / "results/baseline_rating_audit/new_test__old_prompt"
    dst = DATA.parent / "results/shared/baseline/it0000/rating__sm11_old__test"
    if not (src / "raw.jsonl").exists():
        raise SystemExit(f"missing reusable baseline {src}")
    dst.mkdir(parents=True, exist_ok=True)
    copy_exact(src / "raw.jsonl", dst / "raw.jsonl")
    if (src / "summary.json").exists():
        copy_exact(src / "summary.json", dst / "source_summary.json")
    meta = {"reused_from": str(src), "prompt": "prompts/rating_v1.txt",
            "prompt_sha256": common.sha256_file(ROOT / "prompts/rating_v1.txt"),
            "n_lines": sum(1 for _ in open(dst / "raw.jsonl")),
            "note": "Phase 2A.2 baseline copied. Not re-generated. Not a trained-model result.",
            "created_at_utc": common.now_utc()}
    # Meta is written by us; refresh only if the source hash is unchanged.
    raw_sha = common.sha256_file(dst / "raw.jsonl")
    meta["raw_sha256"] = raw_sha
    existing = dst / "run_meta.json"
    if existing.exists():
        old = json.loads(existing.read_text())
        if old.get("raw_sha256") != raw_sha:
            raise SystemExit(f"reused baseline meta does not match raw.jsonl in {dst}")
        return "unchanged"
    dumpj(meta, existing)
    return "created"


def main():
    cfg = load_cfg()
    actions = {}
    for rel in SHARED:
        actions[rel] = copy_exact(P2A / "data" / rel, DATA / rel)
    train_csv = pd.read_csv(DATA / "splits/train.csv", keep_default_na=False, na_values=[""])
    valid = pd.read_csv(DATA / "splits/valid.csv", keep_default_na=False, na_values=[""])
    # Phase 2A permutes Train after sort_values("word") but saves the unsorted split CSV.
    # The CSV itself stays byte-identical to Phase 2A. Do not rewrite it.
    if not valid.word.is_monotonic_increasing:
        raise SystemExit("valid.csv is not sorted by word; valid.jsonl would not match Phase 2A")
    train = train_csv.sort_values("word").reset_index(drop=True)
    if train.word.duplicated().any():
        raise SystemExit("duplicate train words; sort order would be ambiguous")
    templates = {c: common.read_prompt(cfg["conditions"][c]["prompt"]) for c in CONDITIONS}
    built = {}
    for seed_id in NEW_SEEDS:
        built[seed_id] = build_seed(cfg, seed_id, train, valid, templates)
        print(f"prepared {seed_id}", flush=True)
    rng_doc = {
        "rule": "s2–s5: value = 20261220 + 1000 * k + stream "
                "(stream 1 presentation_order, 2 lora_init, 3 shuffle_derangement). "
                "s1 keeps the Phase 2A values and is not derived.",
        "master": 20261220,
        "s1_historical": seed_rngs("s1"),
        "derived": {s: seed_rngs(s) for s in NEW_SEEDS},
        "shared_streams_unchanged": cfg["seeds"],
        "numpy": "np.random.default_rng(value), same Generator as phase2a/scripts/prepare_data.py",
        "lora_init_consumer": "mlx.core.random.seed in phase2a/scripts/train.py",
    }
    dumpj(rng_doc, DATA / "random_seeds.json")
    actions["old_prompt_baseline"] = install_reused_old_prompt_baseline()
    dumpj({"created_at_utc": common.now_utc(), "copied_shared": actions, "seeds": built},
          DATA / "prepare_manifest.json")
    print("prepare_seeds done", actions)


if __name__ == "__main__":
    main()
