"""Auxiliary 11-d rating with the pilot prompt prompts/rating_v1.txt.

Same generation settings and parser as Phase 2A rating. The training prompts and the
primary evaluation prompt are not modified. Full baseline results already produced in
Phase 2A.2 are reused. Smoke runs must pass --allow-unplanned-iteration.

  python phase2b/scripts/evaluate_old_prompt.py --model baseline --seed-id shared
  python phase2b/scripts/evaluate_old_prompt.py --model sm_reduced --seed-id s2 --iteration 1500
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from p2b_common import DATA, OLD_PROMPT_TASK, P2A, ROOT, SM11, common, load_cfg

PLANNED_ITERATIONS = {200, 1500}


def out_dir(results_root, seed_id, model, it):
    return Path(results_root) / seed_id / model / f"it{it:04d}" / OLD_PROMPT_TASK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed-id", required=True)
    ap.add_argument("--iteration", type=int, default=0)
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--adapters-root", default="")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--allow-unplanned-iteration", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg()
    if a.model == "baseline":
        if a.iteration != 0:
            raise SystemExit("baseline old-prompt evaluation is iteration 0")
    elif a.iteration not in PLANNED_ITERATIONS and not a.allow_unplanned_iteration:
        raise SystemExit(f"old-prompt iteration {a.iteration} is outside the frozen plan {sorted(PLANNED_ITERATIONS)}. "
                         "Smoke must pass --allow-unplanned-iteration.")
    words = pd.read_csv(DATA / "splits/test.csv", keep_default_na=False, na_values=[""])
    if list(words.word) != list(pd.read_csv(P2A / "data/splits/test.csv", keep_default_na=False).word):
        raise SystemExit("phase2b test.csv words differ from Phase 2A")
    template = common.read_prompt(cfg["phase2b"]["old_prompt"])
    if Path(cfg["phase2b"]["old_prompt"]).name != "rating_v1.txt":
        raise SystemExit("old prompt path is not the pilot rating_v1.txt")
    gen = dict(cfg["evaluation"]["rating_generation"])
    od = out_dir(a.results_root, a.seed_id, a.model, a.iteration)
    store = common.ResumableJSONL(od / "raw.jsonl", "key")
    meta = {"task": OLD_PROMPT_TASK, "model_condition": a.model, "iteration": a.iteration,
            "seed_id": a.seed_id, "prompt": cfg["phase2b"]["old_prompt"],
            "prompt_sha256": common.sha256_text(template), "words": words.word.tolist(),
            "generation": gen, "dims": SM11, "model": common.load_experiment_config(cfg["experiment_config"])["model"],
            "started_at_utc": common.now_utc(), "note": "auxiliary old-prompt evaluation; not the primary prompt"}
    adapter = None
    if a.model != "baseline":
        d = Path(a.adapters_root) / a.seed_id / a.model / "checkpoints" / f"it{a.iteration:04d}"
        if not (d / "adapters.safetensors").exists():
            raise SystemExit(f"missing checkpoint {d}")
        adapter = str(d)
        meta["adapter"] = common.rel(d)
        meta["adapter_sha256"] = common.sha256_file(d / "adapters.safetensors")
    else:
        meta["adapter"] = None
        meta["adapter_sha256"] = None
    common.check_or_write_run_meta(od / "run_meta.json", meta,
                                   ["model_condition", "iteration", "prompt_sha256", "words", "generation",
                                    "adapter_sha256"])
    todo = [(i, r) for i, r in words.iterrows() if r.word not in store.done]
    if a.limit is not None:
        todo = todo[:max(0, a.limit - len(store.done))]
    print(f"old prompt {a.model} it{a.iteration}: pending {len(todo)} (done {len(store.done)})", flush=True)
    if not todo:
        return
    from mlx_lm import load
    ecfg = common.load_experiment_config(cfg["experiment_config"])
    model, tokenizer = load(common.resolve_model_path(ecfg["model"]["repo_id"], ecfg["model"]["revision"]),
                            adapter_path=adapter)
    t0 = time.perf_counter()
    for i, r in todo:
        shown = str(r.word).upper()
        prompt = common.render_rating_prompt(template, shown)
        seed = cfg["seeds"]["rating_inference"] + int(i)
        out = common.generate_one(model, tokenizer, common.user_messages(prompt), max_tokens=gen["max_tokens"],
                                  temperature=gen["temperature"], top_p=gen["top_p"], top_k=gen["top_k"],
                                  min_p=gen["min_p"], seed=seed)
        vals, parsed = common.parse_rating_response(out["response"], SM11, 0, 5)
        store.write({"key": r.word, "word": r.word, "item_index": int(i), "seed": seed, **out, "values": vals,
                     **parsed, "truncated": out["finish_reason"] == "length", "timestamp_utc": common.now_utc()})
    dt = time.perf_counter() - t0
    with open(od / "timing.jsonl", "a") as f:
        f.write(json.dumps({"n_generated": len(todo), "seconds": dt, "utc": common.now_utc()}) + "\n")
    print(f"old prompt generated {len(todo)} in {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
