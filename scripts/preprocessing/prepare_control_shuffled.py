"""Create and verify the shuffled-rating control training dataset.

Shuffles the 11-dimensional sensorimotor rating vectors as intact vectors across
the 2,000 training words using a fixed seed (20261202) and a uniform derangement
(no word keeps its own original vector). Validation and test JSONL files are
copied unchanged from data/processed/lora/main/.

Usage:
  .venv/bin/python scripts/prepare_control_shuffled.py
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from common import (ROOT, dimension_names, format_rating_answer, load_experiment_config,
                    now_utc, read_prompt, rel, render_rating_prompt, sha256_file,
                    sha256_text, user_messages)


def sample_derangement(n: int, seed: int) -> tuple[np.ndarray, int]:
    """Sample a uniform random derangement of 0..n-1 via rejection sampling."""
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    attempts = 0
    while True:
        attempts += 1
        perm = rng.permutation(n)
        if not np.any(perm == idx):
            return perm, attempts


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--shuffle-seed", type=int, default=20261202)
    ap.add_argument("--out-dir", default="data/processed/control_shuffled")
    args = ap.parse_args()

    cfg = load_experiment_config(args.config)
    dims = dimension_names(cfg)
    decimals = cfg["rating"]["answer_decimals"]
    template = read_prompt(cfg["rating"]["prompt_file"])

    proc_dir = ROOT / cfg["data"]["processed_dir"]
    train_csv = proc_dir / "splits/train.csv"
    excl_csv = proc_dir / "exclusions/excluded_words.csv"
    orig_lora_dir = proc_dir / "lora/main"
    out_dir = ROOT / args.out_dir

    # Load original train split (preserving literal strings like NAN, INF, TRUE, NO)
    dtype_map = {"word": str, "word_shown": str}
    for d in dims:
        dtype_map[f"{d}_target"] = str
    orig = pd.read_csv(train_csv, dtype=dtype_map, keep_default_na=False, na_filter=False)
    for d in dims:
        orig[d] = orig[d].astype(float)

    n = len(orig)
    assert n == cfg["splits"]["n_train"] == 2000, f"Unexpected train size: {n}"

    # Verify WAT target words and excluded words are absent
    wat_targets = {w.casefold() for w in cfg["wat"]["target_words"]}
    excl_df = pd.read_csv(excl_csv, dtype=str, keep_default_na=False, na_filter=False)
    excl_set = {w.casefold() for w in excl_df["word"]}
    train_keys = {w.casefold() for w in orig["word"]}
    assert not (train_keys & wat_targets), "WAT targets found in train split!"
    assert not (train_keys & excl_set), "Excluded words found in train split!"

    # Sample derangement
    perm, attempts = sample_derangement(n, args.shuffle_seed)
    assert len(set(perm.tolist())) == n
    assert int(np.sum(perm == np.arange(n))) == 0

    # Build shuffled table: keep word & word_shown in original row order,
    # move the entire 11-dim rating vector (both float and 2-decimal target strings) from perm[i].
    shuf = orig[["word", "word_shown"]].copy()
    for d in dims:
        shuf[d] = orig[d].values[perm]
    for d in dims:
        shuf[f"{d}_target"] = orig[f"{d}_target"].values[perm]

    # Save shuffled split and mapping table
    (out_dir / "splits").mkdir(parents=True, exist_ok=True)
    shuf_csv = out_dir / "splits/train_shuffled.csv"
    shuf.to_csv(shuf_csv, index=False)

    mapping = pd.DataFrame({
        "row_index": np.arange(n),
        "word": orig["word"].values,
        "word_shown": orig["word_shown"].values,
        "donor_row_index": perm,
        "donor_word": orig["word"].values[perm],
    })
    mapping_csv = out_dir / "mapping.csv"
    mapping.to_csv(mapping_csv, index=False)

    # Build MLX-LM chat JSONL (train shuffled; valid & test copied unchanged)
    def to_messages(row):
        prompt = render_rating_prompt(template, row.word_shown)
        answer = format_rating_answer({d: getattr(row, f"{d}_target") for d in dims}, dims, decimals)
        return {"messages": user_messages(prompt) + [{"role": "assistant", "content": answer}]}

    lora_dir = out_dir / "lora"
    write_jsonl(lora_dir / "train.jsonl", [to_messages(r) for r in shuf.itertuples()])
    for name in ("valid.jsonl", "test.jsonl"):
        shutil.copyfile(orig_lora_dir / name, lora_dir / name)

    # ------------------------------------------------ Verification
    orig_vecs = [tuple(orig.loc[i, [f"{d}_target" for d in dims]]) for i in range(n)]
    shuf_vecs = [tuple(shuf.loc[i, [f"{d}_target" for d in dims]]) for i in range(n)]
    vector_multiset_identical = sorted(orig_vecs) == sorted(shuf_vecs)

    # Exact vector match count (by index = 0; also check identical rounded vectors by chance)
    n_same_donor_index = int(np.sum(perm == np.arange(n)))
    n_identical_target_vector_by_chance = int(sum(orig_vecs[i] == shuf_vecs[i] for i in range(n)))

    # Per-dimension stats (float and rounded)
    dim_stats = {}
    orig_mat = orig[dims].to_numpy(dtype=float)
    shuf_mat = shuf[dims].to_numpy(dtype=float)
    for j, d in enumerate(dims):
        o, s = orig_mat[:, j], shuf_mat[:, j]
        r_before_after = float(np.corrcoef(o, s)[0, 1])
        dim_stats[d] = {
            "orig_mean": float(np.mean(o)),
            "shuf_mean": float(np.mean(s)),
            "orig_sd": float(np.std(o, ddof=1)),
            "shuf_sd": float(np.std(s, ddof=1)),
            "max_sorted_diff": float(np.max(np.abs(np.sort(o) - np.sort(s)))),
            "corr_before_vs_after": r_before_after,
        }

    # Inter-dimension correlation matrix consistency
    orig_corr = np.corrcoef(orig_mat, rowvar=False)
    shuf_corr = np.corrcoef(shuf_mat, rowvar=False)
    corr_matrix_max_abs_diff = float(np.max(np.abs(orig_corr - shuf_corr)))

    # Within-word profile correlation between original and shuffled vectors
    word_profile_corrs = []
    for i in range(n):
        a, b = orig_mat[i], shuf_mat[i]
        if np.std(a) > 0 and np.std(b) > 0:
            word_profile_corrs.append(float(np.corrcoef(a, b)[0, 1]))
    word_profile_corrs = np.array(word_profile_corrs)

    # Token length check using local HF tokenizer (CPU-only, no Metal needed)
    token_check = {}
    try:
        from transformers import AutoTokenizer
        from common import resolve_model_path
        model_path = resolve_model_path(cfg["model"]["repo_id"], cfg["model"]["revision"])
        tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

        def _len_ids(out):
            if hasattr(out, "input_ids"):
                return len(out.input_ids)
            if isinstance(out, dict) and "input_ids" in out:
                return len(out["input_ids"])
            return len(out)

        def get_lengths(jsonl_path):
            prompt_lens, total_lens = [], []
            with open(jsonl_path, encoding="utf-8") as f:
                for line in f:
                    msgs = json.loads(line)["messages"]
                    p_ids = tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True)
                    t_ids = tok.apply_chat_template(msgs, tokenize=True)
                    prompt_lens.append(_len_ids(p_ids))
                    total_lens.append(_len_ids(t_ids))
            return np.array(prompt_lens), np.array(total_lens)

        orig_p, orig_t = get_lengths(orig_lora_dir / "train.jsonl")
        shuf_p, shuf_t = get_lengths(lora_dir / "train.jsonl")
        orig_a = orig_t - orig_p
        shuf_a = shuf_t - shuf_p

        # Check exact batch order match (mirrors mlx_lm.tuner.trainer.iterate_batches)
        orig_order = sorted(range(n), key=lambda i: int(orig_t[i]))
        shuf_order = sorted(range(n), key=lambda i: int(shuf_t[i]))
        token_check = {
            "prompt_tokens_identical_per_item": bool(np.array_equal(orig_p, shuf_p)),
            "total_tokens_identical_per_item": bool(np.array_equal(orig_t, shuf_t)),
            "answer_tokens_identical_per_item": bool(np.array_equal(orig_a, shuf_a)),
            "length_sort_order_identical": orig_order == shuf_order,
            "orig_prompt_min_max_mean": [int(orig_p.min()), int(orig_p.max()), float(orig_p.mean())],
            "shuf_prompt_min_max_mean": [int(shuf_p.min()), int(shuf_p.max()), float(shuf_p.mean())],
            "orig_answer_min_max_mean": [int(orig_a.min()), int(orig_a.max()), float(orig_a.mean())],
            "shuf_answer_min_max_mean": [int(shuf_a.min()), int(shuf_a.max()), float(shuf_a.mean())],
            "orig_total_min_max_mean": [int(orig_t.min()), int(orig_t.max()), float(orig_t.mean())],
            "shuf_total_min_max_mean": [int(shuf_t.min()), int(shuf_t.max()), float(shuf_t.mean())],
        }
    except Exception as e:
        token_check = {"error": str(e)}

    verification = {
        "created_at_utc": now_utc(),
        "shuffle_seed": args.shuffle_seed,
        "derangement_attempts": attempts,
        "n_train_words": n,
        "words_identical_and_same_order": bool(orig["word"].equals(shuf["word"])),
        "wat_targets_in_train": 0,
        "excluded_words_in_train": 0,
        "vector_multiset_identical": vector_multiset_identical,
        "n_same_donor_index": n_same_donor_index,
        "n_identical_target_vector_by_chance": n_identical_target_vector_by_chance,
        "corr_matrix_max_abs_diff": corr_matrix_max_abs_diff,
        "per_dimension_stats": dim_stats,
        "mean_dim_corr_before_vs_after": float(np.mean([v["corr_before_vs_after"] for v in dim_stats.values()])),
        "within_word_profile_corr_before_vs_after": {
            "n": int(len(word_profile_corrs)),
            "mean": float(np.mean(word_profile_corrs)),
            "sd": float(np.std(word_profile_corrs, ddof=1)),
            "median": float(np.median(word_profile_corrs)),
        },
        "token_length_check": token_check,
        "valid_jsonl_matches_main": sha256_file(orig_lora_dir / "valid.jsonl") == sha256_file(lora_dir / "valid.jsonl"),
        "test_jsonl_matches_main": sha256_file(orig_lora_dir / "test.jsonl") == sha256_file(lora_dir / "test.jsonl"),
        "files": {
            rel(shuf_csv): sha256_file(shuf_csv),
            rel(mapping_csv): sha256_file(mapping_csv),
            rel(lora_dir / "train.jsonl"): sha256_file(lora_dir / "train.jsonl"),
            rel(lora_dir / "valid.jsonl"): sha256_file(lora_dir / "valid.jsonl"),
            rel(lora_dir / "test.jsonl"): sha256_file(lora_dir / "test.jsonl"),
        },
    }

    ver_path = out_dir / "verification.json"
    ver_path.write_text(json.dumps(verification, indent=2, ensure_ascii=False))
    print(json.dumps({
        "n_train_words": verification["n_train_words"],
        "derangement_attempts": verification["derangement_attempts"],
        "vector_multiset_identical": verification["vector_multiset_identical"],
        "n_same_donor_index": verification["n_same_donor_index"],
        "n_identical_target_vector_by_chance": verification["n_identical_target_vector_by_chance"],
        "corr_matrix_max_abs_diff": verification["corr_matrix_max_abs_diff"],
        "mean_dim_corr_before_vs_after": verification["mean_dim_corr_before_vs_after"],
        "within_word_profile_corr_mean": verification["within_word_profile_corr_before_vs_after"]["mean"],
        "token_length_check": verification["token_length_check"],
        "valid_jsonl_matches_main": verification["valid_jsonl_matches_main"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
