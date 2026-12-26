"""Word Allocation Task (WAT) for the base model or base + LoRA adapter.

Examples:
  python scripts/run_wat.py --wat-config configs/wat_smoke.yaml --condition baseline --out-root results/smoke
  python scripts/run_wat.py --wat-config configs/wat_main.yaml --condition finetuned --adapter adapters/main/<run>

The trial plan (stimulus order + per-trial seed) is written once to data/processed/wat_plans/<plan_name>.csv
and reused by every condition. Each trial is a fresh single-turn conversation; the model is loaded once.
Outputs: <out-root>/<condition>/wat/<plan_name>/{run_meta.json, raw.jsonl, parsed.csv, summary.json}
Re-running the same command resumes from the first trial without a record.
"""

import argparse
import itertools
import json
import math
import time

import numpy as np
import pandas as pd

from common import (ROOT, ResumableJSONL, check_or_write_run_meta, generate_one, git_commit, load_experiment_config,
                    load_model, load_yaml, now_utc, parse_wat_response, read_prompt, rel, render_wat_prompt,
                    sha256_file, sha256_text, user_messages)


def build_plan(wcfg):
    words, n = list(wcfg["words"]), wcfg["n_trials"]
    rng = np.random.default_rng(wcfg["plan_seed"])
    mode = wcfg["order_mode"]
    if mode == "fixed":
        orders = [words] * n
    elif mode == "random":
        orders = [list(rng.permutation(words)) for _ in range(n)]
    elif mode == "counterbalance":
        perms = [list(p) for p in itertools.permutations(words)]
        orders = []
        for _ in range(math.ceil(n / len(perms))):
            orders += [perms[i] for i in rng.permutation(len(perms))]
        orders = orders[:n]
    elif mode == "counterbalance_shuffled":
        perms = [list(p) for p in itertools.permutations(words)]
        if n % len(perms):
            raise SystemExit(f"n_trials={n} is not a multiple of {len(perms)} permutations")
        pool = perms * (n // len(perms))
        orders = [pool[i] for i in rng.permutation(len(pool))]
    else:
        raise SystemExit(f"Unknown order_mode {mode}")
    return pd.DataFrame({
        "trial": range(n),
        "order": ["|".join(o) for o in orders],
        "seed": [wcfg["trial_seed_base"] + i for i in range(n)],
    })


def load_or_create_plan(wcfg, cfg_path):
    path = ROOT / "data/processed/wat_plans" / f"{wcfg['plan_name']}.csv"
    plan = build_plan(wcfg)
    if path.exists():
        existing = pd.read_csv(path, dtype={"order": str}, keep_default_na=False)
        if not existing.equals(plan):
            raise SystemExit(f"{rel(path)} differs from what {cfg_path} now specifies; use a new plan_name.")
        return existing, path
    path.parent.mkdir(parents=True, exist_ok=True)
    plan.to_csv(path, index=False)
    return plan, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--wat-config", required=True)
    ap.add_argument("--condition", required=True, choices=["baseline", "finetuned"])
    ap.add_argument("--adapter")
    ap.add_argument("--out-root", default="results")
    ap.add_argument("--limit", type=int, help="run only the first N trials of the plan")
    ap.add_argument("--plan-only", action="store_true", help="create/verify the trial plan and exit")
    args = ap.parse_args()

    if args.condition == "finetuned" and not args.adapter:
        ap.error("--adapter is required for --condition finetuned")
    if args.condition == "baseline" and args.adapter:
        ap.error("--adapter must not be given for --condition baseline")

    cfg = load_experiment_config(args.config)
    wcfg = load_yaml(args.wat_config)
    main_words = {w.casefold() for w in cfg["wat"]["target_words"]}
    uses_main_words = bool(main_words & {w.casefold() for w in wcfg["words"]})
    if uses_main_words and wcfg.get("status") != "confirmed":
        raise SystemExit(f"{args.wat_config} uses the main WAT words but status is '{wcfg.get('status')}'. "
                         "Confirm the settings and set status: confirmed first.")
    if wcfg.get("status") == "smoke" and uses_main_words:
        raise SystemExit("Smoke configs must not use the main WAT words.")

    lo, hi = wcfg["coordinate_range"]
    gen = wcfg["generation"]
    template = read_prompt(wcfg["prompt_file"])
    plan, plan_path = load_or_create_plan(wcfg, args.wat_config)
    if args.plan_only:
        print(f"plan: {rel(plan_path)}  sha256={sha256_file(plan_path)}")
        print(plan.order.value_counts().sort_index().to_string())
        print("--- prompt for trial 0 ---")
        print(render_wat_prompt(template, plan.order[0].split("|"), wcfg["item_prefix"], wcfg["item_separator"]))
        return
    if args.limit:
        plan = plan.head(args.limit)

    out_dir = ROOT / args.out_root / args.condition / "wat" / wcfg["plan_name"]
    adapter_file = ROOT / args.adapter / "adapters.safetensors" if args.adapter else None
    meta = {
        "task": "word_allocation_task",
        "condition": args.condition,
        "started_at_utc": now_utc(),
        "model": cfg["model"],
        "adapter": rel(ROOT / args.adapter) if args.adapter else None,
        "adapter_sha256": sha256_file(adapter_file) if adapter_file else None,
        "wat_config": wcfg,
        "plan_file": rel(plan_path),
        "plan_sha256": sha256_file(plan_path),
        "prompt_sha256": sha256_text(template),
        "git": git_commit(),
    }
    check_or_write_run_meta(out_dir / "run_meta.json", meta,
                            ["condition", "model", "adapter", "adapter_sha256", "wat_config", "plan_sha256",
                             "prompt_sha256"])
    store = ResumableJSONL(out_dir / "raw.jsonl", key_field="trial")
    todo = plan[~plan.trial.isin(store.done)]
    print(f"{len(plan)} trials, {len(plan) - len(todo)} already done, {len(todo)} to run -> {rel(out_dir)}")

    if len(todo):
        model, tokenizer, _ = load_model(cfg, args.adapter)
        t0 = time.perf_counter()
        for k, row in enumerate(todo.itertuples()):
            order = row.order.split("|")
            prompt = render_wat_prompt(template, order, wcfg["item_prefix"], wcfg["item_separator"])
            out = generate_one(model, tokenizer, user_messages(prompt), max_tokens=gen["max_tokens"],
                               temperature=gen["temperature"], top_p=gen["top_p"], top_k=gen["top_k"],
                               min_p=gen["min_p"], seed=int(row.seed))
            coords, parsed = parse_wat_response(out["response"], wcfg["words"], lo, hi)
            store.write({
                "trial": int(row.trial), "order": order, "seed": int(row.seed), **out,
                "truncated": out["finish_reason"] == "length",
                "coordinates": {w: list(c) if c else None for w, c in coords.items()},
                **parsed,
                "timestamp_utc": now_utc(),
            })
            el = time.perf_counter() - t0
            print(f"[{k + 1}/{len(todo)}] trial={row.trial} issues={parsed['word_issues'] or '-'} "
                  f"strict={parsed['strict_format']} {out['generation_tps']:.1f} tok/s "
                  f"peak={out['peak_memory_gb']:.2f}GB elapsed={el:.0f}s", flush=True)

    write_parsed(store.read_all(), wcfg["words"], out_dir)


def write_parsed(records, words, out_dir):
    rows = []
    for r in sorted(records, key=lambda r: r["trial"]):
        row = {"trial": r["trial"], "order": "|".join(r["order"]), "seed": r["seed"],
               "finish_reason": r["finish_reason"], "truncated": r["truncated"],
               "strict_format": r["strict_format"],
               "valid_trial": not r["word_issues"] and not r["truncated"],
               "n_unparsed_lines": len(r["unparsed_lines"]), "n_unknown_word_lines": len(r["unknown_word_lines"])}
        for w in words:
            c = r["coordinates"][w]
            row[f"{w}_x"], row[f"{w}_y"] = (c[0], c[1]) if c else (None, None)
            row[f"{w}_issue"] = r["word_issues"].get(w, "")
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "parsed.csv", index=False)
    summ = {"n_trials": len(df), "n_valid_trials": int(df.valid_trial.sum()),
            "n_strict_format": int(df.strict_format.sum()), "n_truncated": int(df.truncated.sum())}
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
