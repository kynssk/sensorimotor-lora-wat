"""Sensorimotor rating task for the base model or base + LoRA adapter.

Examples:
  # baseline on the final test split (main run)
  python scripts/run_rating.py --condition baseline --split test --allow-test --run-name main
  # fine-tuned
  python scripts/run_rating.py --condition finetuned --adapter adapters/main/<run> --split test --allow-test --run-name main
  # explicit words (smoke tests)
  python scripts/run_rating.py --condition baseline --split train --words SIMPLETON FORTUNE --out-root results/smoke --run-name smoke

Outputs: <out-root>/<condition>/rating/<run-name>/{run_meta.json, raw.jsonl, parsed.csv}
Each word is a fresh single-turn conversation; the model is loaded once. Re-running the same command resumes.
"""

import argparse
import json
import time

import pandas as pd

from common import (ROOT, ResumableJSONL, check_or_write_run_meta, dimension_names, generate_one, git_commit,
                    load_experiment_config,
                    load_model, load_yaml, now_utc, parse_rating_response, read_prompt, rel, render_rating_prompt,
                    sha256_file, sha256_text, user_messages)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--eval-config", default="configs/rating_eval.yaml")
    ap.add_argument("--condition", required=True, choices=["baseline", "finetuned"])
    ap.add_argument("--adapter", help="adapter directory (required for --condition finetuned)")
    ap.add_argument("--split", default="valid", help="train | valid | test | wat_targets (data/processed/splits/<split>.csv)")
    ap.add_argument("--words", nargs="*", help="subset of words from the split (default: all)")
    ap.add_argument("--words-file", help="text file, one word per line, subset of the split")
    ap.add_argument("--limit", type=int, help="first N words of the split")
    ap.add_argument("--allow-test", action="store_true", help="required to touch the final test split")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out-root", default="results")
    ap.add_argument("--temperature", type=float, help="override eval-config temperature")
    args = ap.parse_args()

    if args.condition == "finetuned" and not args.adapter:
        ap.error("--adapter is required for --condition finetuned")
    if args.condition == "baseline" and args.adapter:
        ap.error("--adapter must not be given for --condition baseline")
    if args.split == "test" and not args.allow_test:
        ap.error("the final test split needs --allow-test (do not use it for smoke tests or tuning)")

    cfg = load_experiment_config(args.config)
    ecfg = load_yaml(args.eval_config)
    gen = dict(ecfg["generation"])
    if args.temperature is not None:
        gen["temperature"] = args.temperature
    dims = dimension_names(cfg)
    lo, hi = cfg["dimensions"]["scale"]["min"], cfg["dimensions"]["scale"]["max"]
    template = read_prompt(cfg["rating"]["prompt_file"])

    split_path = ROOT / cfg["data"]["processed_dir"] / "splits" / f"{args.split}.csv"
    items = pd.read_csv(split_path, dtype={"word": str, "word_shown": str}, keep_default_na=False)
    selected = args.words or []
    if args.words_file:
        selected += [l.strip() for l in (ROOT / args.words_file).read_text().splitlines() if l.strip()]
    if selected:
        wanted = [w.strip().upper() for w in selected]
        missing = sorted(set(wanted) - set(items.word))
        if missing:
            raise SystemExit(f"Words not in split '{args.split}': {missing}")
        items = items.set_index("word").loc[wanted].reset_index()
    if args.limit:
        items = items.head(args.limit)

    out_dir = ROOT / args.out_root / args.condition / "rating" / args.run_name
    adapter_file = ROOT / args.adapter / "adapters.safetensors" if args.adapter else None
    meta = {
        "task": "sensorimotor_rating",
        "condition": args.condition,
        "started_at_utc": now_utc(),
        "model": cfg["model"],
        "adapter": rel(ROOT / args.adapter) if args.adapter else None,
        "adapter_sha256": sha256_file(adapter_file) if adapter_file else None,
        "split": args.split,
        "split_sha256": sha256_file(split_path),
        "words": items.word.tolist(),
        "prompt_file": cfg["rating"]["prompt_file"],
        "prompt_sha256": sha256_text(template),
        "word_case": cfg["rating"]["word_case"],
        "generation": gen,
        "scale": [lo, hi],
        "git": git_commit(),
    }
    check_or_write_run_meta(out_dir / "run_meta.json", meta,
                            ["condition", "model", "adapter", "adapter_sha256", "split_sha256", "words",
                             "prompt_sha256", "word_case", "generation"])
    store = ResumableJSONL(out_dir / "raw.jsonl", key_field="word")
    todo = items[~items.word.isin(store.done)]
    print(f"{len(items)} words, {len(items) - len(todo)} already done, {len(todo)} to run -> {rel(out_dir)}")

    if len(todo):
        model, tokenizer, model_path = load_model(cfg, args.adapter)
        t_start = time.perf_counter()
        for k, row in enumerate(todo.itertuples()):
            idx = int(items.index[items.word == row.word][0])
            seed = gen["seed"] + idx
            prompt = render_rating_prompt(template, row.word_shown)
            out = generate_safe(model, tokenizer, prompt, gen, seed)
            values, parsed = parse_rating_response(out["response"], dims, lo, hi)
            rec = {
                "word": row.word,
                "item_index": idx,
                "word_shown": row.word_shown,
                "seed": seed,
                **out,
                "truncated": out["finish_reason"] == "length",
                "values": values,
                **parsed,
                "timestamp_utc": now_utc(),
            }
            store.write(rec)
            if k % 10 == 0 or k == len(todo) - 1:
                el = time.perf_counter() - t_start
                print(f"[{k + 1}/{len(todo)}] {row.word}: valid_dims={parsed['n_valid_dimensions']}/11 "
                      f"finish={out['finish_reason']} {out['generation_tps']:.1f} tok/s "
                      f"peak={out['peak_memory_gb']:.2f}GB elapsed={el:.0f}s", flush=True)

    write_parsed(store.read_all(), items, dims, out_dir)


def generate_safe(model, tokenizer, prompt, gen, seed):
    return generate_one(model, tokenizer, user_messages(prompt), max_tokens=gen["max_tokens"],
                        temperature=gen["temperature"], top_p=gen["top_p"], top_k=gen["top_k"],
                        min_p=gen["min_p"], seed=seed)


def write_parsed(records, items, dims, out_dir):
    human = items.set_index("word")
    rows = []
    for r in sorted(records, key=lambda r: r["item_index"]):
        row = {"word": r["word"], "item_index": r["item_index"], "finish_reason": r["finish_reason"],
               "truncated": r["truncated"], "strict_format": r["strict_format"],
               "n_valid_dimensions": r["n_valid_dimensions"],
               "all_dimensions_valid": r["n_valid_dimensions"] == len(dims) and not r["truncated"],
               "n_unparsed_lines": len(r["unparsed_lines"]), "n_unknown_key_lines": len(r["unknown_key_lines"]),
               "generation_tokens": r["generation_tokens"]}
        for d in dims:
            row[f"{d}_model"] = r["values"][d]
            row[f"{d}_issue"] = r["dimension_issues"].get(d, "")
            row[f"{d}_human"] = human.loc[r["word"], d] if r["word"] in human.index else None
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "parsed.csv", index=False)
    summ = {
        "n_items": len(df),
        "n_all_dimensions_valid": int(df.all_dimensions_valid.sum()) if len(df) else 0,
        "n_strict_format": int(df.strict_format.sum()) if len(df) else 0,
        "n_truncated": int(df.truncated.sum()) if len(df) else 0,
        "valid_per_dimension": {d: int(df[f"{d}_model"].notna().sum()) for d in dims} if len(df) else {},
    }
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
