"""Phase 2A evaluation runner: all tasks due for one (model, iteration) in one process (model loaded once).

  python phase2a/scripts/evaluate.py --model baseline                 # iteration 0 (shared baseline)
  python phase2a/scripts/evaluate.py --model sm_reduced --iteration 500
  python phase2a/scripts/evaluate.py --list                           # all planned jobs and their status

Tasks (fixed in configs/phase2a.yaml before training):
  rating   prompt_key in {sm11, sm4, ctrl_a, ctrl_b} x item set in {valid, test, recall}; greedy decoding
           - own-task: the condition's training prompt (Valid at valid_iterations, Test at test_iterations,
             Train-word recall probe at recall_iterations)
           - cross-task: common 11-d SM prompt (= sm11) on Test at test_iterations for every condition
           - baseline (iteration 0): every prompt on every item set, run once and shared by all conditions
  wat      existing WAT (plan main_v2, original prompt, T=1.0, top_p=1.0, 100 tokens, no history)
  if       instruction-following control items (T=1.0, top_p=1.0, 100 tokens, per-item seed)
Outputs: phase2a/results/<seed_id>/<model>/it<NNNN>/<task>/{raw.jsonl, run_meta.json}
A task whose raw.jsonl already holds every item is skipped; partial tasks resume at the first missing item.
"""

import argparse
import json
import time
import traceback
from pathlib import Path

import pandas as pd

from p2a_common import CONDITIONS, DATA, P2A, ROOT, SM4, SM11, checkpoint_dir, common, dumpj, exp_cfg, load_cfg

PROMPT_OF = {"sm_full": "sm11", "shuffled_full": "sm11", "sm_reduced": "sm4", "shuffled_reduced": "sm4",
             "control_a": "ctrl_a", "control_b": "ctrl_b"}
PROMPT_COND = {"sm11": "sm_full", "sm4": "sm_reduced", "ctrl_a": "control_a", "ctrl_b": "control_b"}


def prompt_dims(cfg, key):
    c = cfg["conditions"][PROMPT_COND[key]]
    return common.read_prompt(c["prompt"]), c["dims"]


def item_table(seed_id, item_set):
    if item_set == "recall":
        return pd.read_csv(DATA / f"eval_items/recall_probe_{seed_id}.csv", keep_default_na=False, na_values=[""])
    return pd.read_csv(DATA / f"splits/{item_set}.csv", keep_default_na=False, na_values=[""])


def planned_jobs(cfg):
    """[(model, iteration, task_name)] task_name: rating__<prompt>__<items> | wat | if"""
    ev = cfg["evaluation"]
    jobs = []
    for key in ("sm11", "sm4", "ctrl_a", "ctrl_b"):
        for items in ("valid", "test", "recall"):
            jobs.append(("baseline", 0, f"rating__{key}__{items}"))
    jobs += [("baseline", 0, "wat"), ("baseline", 0, "if")]
    for cond in CONDITIONS:
        own = PROMPT_OF[cond]
        its = sorted(set(ev["valid_iterations"] + ev["test_iterations"] + ev["wat_iterations"] + ev["if_iterations"]
                         + ev["recall_iterations"]) - {0})
        for it in its:
            t = []
            if it in ev["valid_iterations"]:
                t.append(f"rating__{own}__valid")
            if it in ev["test_iterations"]:
                t.append(f"rating__{own}__test")
                if own != "sm11":
                    t.append("rating__sm11__test")
            if it in ev["recall_iterations"]:
                t.append(f"rating__{own}__recall")
            if it in ev["wat_iterations"]:
                t.append("wat")
            if it in ev["if_iterations"]:
                t.append("if")
            jobs += [(cond, it, x) for x in t]
    return jobs


def out_dir(results_root, seed_id, model, it, task):
    return Path(results_root) / seed_id / model / f"it{it:04d}" / task


def n_expected(cfg, seed_id, task):
    if task == "wat":
        return len(pd.read_csv(ROOT / cfg["evaluation"]["wat_plan_file"]))
    if task == "if":
        return sum(1 for _ in open(P2A / "prompts/if_task/items.jsonl"))
    return len(item_table(seed_id, task.split("__")[2]))


def n_done(path):
    f = path / "raw.jsonl"
    if not f.exists():
        return 0
    return len(common.ResumableJSONL(f, "key").done)


def run_task(cfg, seed_id, model_name, it, task, model, tokenizer, adapter_info, res_root, limit=None):
    od = out_dir(res_root, seed_id, model_name, it, task)
    store = common.ResumableJSONL(od / "raw.jsonl", "key")
    base_meta = {"task": task, "model_condition": model_name, "iteration": it, "seed_id": seed_id,
                 "model": exp_cfg(cfg)["model"], **adapter_info, "started_at_utc": common.now_utc()}
    if task.startswith("rating"):
        _, key, items_name = task.split("__")
        template, dims = prompt_dims(cfg, key)
        gen = cfg["evaluation"]["rating_generation"]
        items = item_table(seed_id, items_name)
        todo = [(i, r) for i, r in items.iterrows() if r.word not in store.done]
        meta = {**base_meta, "prompt_key": key, "prompt_sha256": common.sha256_text(template), "dims": dims,
                "items": items_name, "words": items.word.tolist(), "generation": gen}
        cmp = ["model_condition", "iteration", "adapter_sha256", "prompt_sha256", "words", "generation"]
        units = [(r.word, i, common.render_rating_prompt(template, r.word.upper()), gen,
                  cfg["seeds"]["rating_inference"] + i) for i, r in todo]
    elif task == "wat":
        wcfg = common.load_yaml(cfg["evaluation"]["wat_config"])
        template = common.read_prompt(wcfg["prompt_file"])
        plan = pd.read_csv(ROOT / cfg["evaluation"]["wat_plan_file"], dtype={"order": str}, keep_default_na=False)
        meta = {**base_meta, "wat_config": wcfg, "plan_sha256": common.sha256_file(ROOT / cfg["evaluation"]["wat_plan_file"]),
                "prompt_sha256": common.sha256_text(template)}
        cmp = ["model_condition", "iteration", "adapter_sha256", "wat_config", "plan_sha256", "prompt_sha256"]
        units = [(int(r.trial), int(r.trial), common.render_wat_prompt(template, r.order.split("|"), wcfg["item_prefix"],
                                                                      wcfg["item_separator"]), wcfg["generation"],
                  int(r.seed)) for r in plan.itertuples() if int(r.trial) not in store.done]
        orders = dict(zip(plan.trial, plan.order))
    else:
        from if_task import load_items, score
        items = load_items()
        gen = cfg["evaluation"]["if_generation"]
        meta = {**base_meta, "items_sha256": common.sha256_file(P2A / "prompts/if_task/items.jsonl"), "generation": gen}
        cmp = ["model_condition", "iteration", "adapter_sha256", "items_sha256", "generation"]
        units = [(it_["item"], it_["item"], it_["prompt"], gen, cfg["seeds"]["if_inference_base"] + it_["item"])
                 for it_ in items if it_["item"] not in store.done]
    common.check_or_write_run_meta(od / "run_meta.json", meta, cmp)
    if limit:
        units = units[:max(0, limit - len(store.done))]
    t0 = time.perf_counter()
    for key, idx, prompt, gen, seed in units:
        for attempt in range(3):
            try:
                out = common.generate_one(model, tokenizer, common.user_messages(prompt), max_tokens=gen["max_tokens"],
                                          temperature=gen["temperature"], top_p=gen["top_p"], top_k=gen["top_k"],
                                          min_p=gen["min_p"], seed=seed)
                break
            except Exception:
                with open(od / "errors.jsonl", "a") as f:
                    f.write(json.dumps({"key": key, "attempt": attempt, "error": traceback.format_exc(),
                                        "utc": common.now_utc()}) + "\n")
                if attempt == 2:
                    raise
        rec = {"key": key, "index": idx, "seed": seed, **out, "truncated": out["finish_reason"] == "length",
               "timestamp_utc": common.now_utc()}
        if task.startswith("rating"):
            vals, parsed = common.parse_rating_response(out["response"], dims, 0, 5)
            rec.update({"values": vals, **parsed})
        elif task == "wat":
            rec["order"] = orders[key].split("|")
            coords, parsed = common.parse_wat_response(out["response"], wcfg["words"], *wcfg["coordinate_range"])
            rec.update({"coordinates": {w: list(c) if c else None for w, c in coords.items()}, **parsed})
        else:
            rec["score"] = score(items[key], out["response"])
        store.write(rec)
    dt = time.perf_counter() - t0
    with open(od / "timing.jsonl", "a") as f:
        f.write(json.dumps({"n_generated": len(units), "seconds": dt, "utc": common.now_utc()}) + "\n")
    return len(units), dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="baseline or a condition")
    ap.add_argument("--iteration", type=int, default=0)
    ap.add_argument("--seed-id", default="s1")
    ap.add_argument("--tasks", nargs="*", help="restrict to these task names")
    ap.add_argument("--results-root", default=str(P2A / "results"))
    ap.add_argument("--adapters-root", default=str(P2A / "adapters"))
    ap.add_argument("--limit", type=int, help="items per task (smoke tests only)")
    ap.add_argument("--extra-tasks", nargs="*", default=[], help="smoke tests: run tasks not in the plan")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg()
    jobs = planned_jobs(cfg)
    if a.list:
        rows = [{"model": m, "iteration": i, "task": t,
                 "done": n_done(out_dir(a.results_root, a.seed_id, m, i, t)),
                 "expected": n_expected(cfg, a.seed_id, t)} for m, i, t in jobs]
        df = pd.DataFrame(rows)
        print(df.to_string())
        print(f"{len(df)} tasks, complete: {(df.done >= df.expected).sum()}, items {df.done.sum()}/{df.expected.sum()}")
        return
    if a.model == "baseline" and a.iteration != 0:
        raise SystemExit("baseline is iteration 0")
    if a.model != "baseline" and a.iteration == 0:
        raise SystemExit("iteration 0 is the shared baseline; use --model baseline")
    tasks = [t for m, i, t in jobs if m == a.model and i == a.iteration] + a.extra_tasks
    if a.tasks:
        tasks = [t for t in tasks if t in a.tasks]
    pending = [t for t in tasks
               if n_done(out_dir(a.results_root, a.seed_id, a.model, a.iteration, t)) <
               (a.limit or n_expected(cfg, a.seed_id, t))]
    print(f"{a.model} it{a.iteration}: {len(tasks)} tasks, {len(pending)} pending: {pending}")
    if not pending:
        return
    adapter, info = None, {"adapter": None, "adapter_sha256": None}
    if a.model != "baseline":
        d = Path(a.adapters_root) / a.seed_id / a.model / "checkpoints" / f"it{a.iteration:04d}"
        if not (d / "adapters.safetensors").exists():
            raise SystemExit(f"missing checkpoint {d}")
        adapter = str(d)
        info = {"adapter": common.rel(d), "adapter_sha256": common.sha256_file(d / "adapters.safetensors")}
    t0 = time.perf_counter()
    from mlx_lm import load
    ecfg = exp_cfg(cfg)
    model, tokenizer = load(common.resolve_model_path(ecfg["model"]["repo_id"], ecfg["model"]["revision"]),
                            adapter_path=adapter)
    load_s = time.perf_counter() - t0
    log = []
    for t in pending:
        n, dt = run_task(cfg, a.seed_id, a.model, a.iteration, t, model, tokenizer, info, a.results_root, a.limit)
        log.append({"task": t, "n_generated": n, "seconds": dt, "sec_per_item": dt / n if n else None})
        print(f"  {t}: {n} items in {dt:.0f}s", flush=True)
    rec = {"model": a.model, "iteration": a.iteration, "seed_id": a.seed_id, "model_load_seconds": load_s,
           "tasks": log, "utc": common.now_utc()}
    with open(Path(a.results_root) / a.seed_id / "eval_sessions.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
