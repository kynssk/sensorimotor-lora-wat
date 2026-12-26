"""Completeness and consistency audit of saved Phase 2B results. No generation."""

import json
from pathlib import Path

import pandas as pd
import yaml

from p2b_common import CONDITIONS, DATA, NEW_SEEDS, P2A, P2B, ROOT, common, dumpj

CKPTS = [100, 200, 300, 400, 500, 1000, 1500]
VALID_IT = [100, 200, 300, 400, 500, 1000, 1500]
FULL_IT = [200, 500, 1000, 1500]
OLD_IT = [200, 1500]
OWN = {"sm_full": "sm11", "shuffled_full": "sm11", "sm_reduced": "sm4", "shuffled_reduced": "sm4",
       "control_a": "ctrl_a", "control_b": "ctrl_b"}


def expected_tasks(cond, it):
    own = OWN[cond]
    tasks = []
    if it in VALID_IT:
        tasks.append(f"rating__{own}__valid")
    if it in FULL_IT:
        tasks.append(f"rating__{own}__test")
        if own != "sm11":
            tasks.append("rating__sm11__test")
        tasks.append(f"rating__{own}__recall")
        tasks.extend(["wat", "if"])
    if it in OLD_IT:
        tasks.append("rating__sm11_old__test")
    return tasks


def expected_n(task, seed):
    if task == "wat":
        return 120
    if task == "if":
        return 80
    if task.endswith("__valid") or task.endswith("__test") or task.endswith("old__test"):
        return 200
    if task.endswith("__recall"):
        return len(pd.read_csv(DATA / f"eval_items/recall_probe_{seed}.csv"))
    raise ValueError(task)


def read_jsonl(path):
    rows, bad = [], []
    with open(path) as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                bad.append({"line": i, "error": str(e)})
    return rows, bad


def main():
    out = P2B / "analysis" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    problems = []
    file_rows = []
    oov_rows = []
    train_rows = []
    cfg = yaml.safe_load((P2B / "configs/phase2b.yaml").read_text())
    cfg_a = yaml.safe_load((P2A / "configs/phase2a.yaml").read_text())
    for key in ("lora", "conditions", "evaluation"):
        if cfg[key] != cfg_a[key]:
            problems.append(f"phase2b.yaml {key} differs from phase2a.yaml")
    seeds_saved = json.loads((P2B / "data/random_seeds.json").read_text())
    for seed in NEW_SEEDS:
        if cfg["training_seeds"][seed] != seeds_saved["derived"][seed]:
            problems.append(f"{seed} yaml seeds differ from random_seeds.json")
    for name in ("train.csv", "valid.csv", "test.csv"):
        a = common.sha256_file(P2A / "data/splits" / name)
        b = common.sha256_file(DATA / "splits" / name)
        if a != b:
            problems.append(f"split {name} differs from Phase 2A")
    if common.sha256_file(P2A / "data/splits/scaling_params.json") != common.sha256_file(DATA / "splits/scaling_params.json"):
        problems.append("scaling_params.json differs from Phase 2A")

    # Shared baseline old prompt and Phase 2A baseline WAT/IF/rating must still be present.
    base_old = P2B / "results/shared/baseline/it0000/rating__sm11_old__test/raw.jsonl"
    if not base_old.exists():
        problems.append("missing shared old-prompt baseline")
    else:
        rows, bad = read_jsonl(base_old)
        if bad or len({r["key"] for r in rows}) != 200 or len(rows) != 200:
            problems.append(f"shared old-prompt baseline incomplete: lines={len(rows)} bad={len(bad)}")

    s1_old_missing = []
    for cond in CONDITIONS:
        for it in OLD_IT:
            p = P2B / "results/s1" / cond / f"it{it:04d}" / "rating__sm11_old__test" / "raw.jsonl"
            if not p.exists():
                s1_old_missing.append(str(p.relative_to(P2B)))
                continue
            rows, bad = read_jsonl(p)
            keys = [r.get("key") for r in rows]
            if bad or len(rows) != 200 or len(set(keys)) != 200:
                problems.append(f"s1 old prompt {cond} it{it}: lines={len(rows)} unique={len(set(keys))} bad={len(bad)}")
            for r in rows:
                if r.get("invalid_token_ids"):
                    oov_rows.append({"seed": "s1", "model": cond, "iteration": it, "task": "rating__sm11_old__test",
                                     "key": r.get("key"), "invalid_token_ids": r["invalid_token_ids"]})
    if s1_old_missing:
        problems.append("missing s1 old-prompt files: " + ", ".join(s1_old_missing))

    for seed in NEW_SEEDS:
        init_hashes = {}
        for cond in CONDITIONS:
            ad = P2B / "adapters" / seed / cond
            summary_path = ad / "train_summary.json"
            if not summary_path.exists():
                problems.append(f"missing {summary_path.relative_to(P2B)}")
                continue
            summary = json.loads(summary_path.read_text())
            meta = json.loads((ad / "run_meta.json").read_text())
            init_hashes[cond] = meta.get("lora_init_sha256")
            finite = summary.get("all_losses_finite")
            train_rows.append({
                "seed": seed, "condition": cond,
                "all_losses_finite": finite,
                "iterations_logged": summary.get("batch_audit", {}).get("iterations_logged"),
                "batch_words_match_schedule": summary.get("batch_audit", {}).get("batch_words_match_schedule"),
                "resumed": summary.get("resumed"),
                "final_train_loss": summary.get("final_train_loss"),
                "peak_memory_gb": summary.get("peak_memory_gb"),
                "wall_seconds": summary.get("wall_seconds_since_start_incl_interruptions"),
                "lora_init_sha256": meta.get("lora_init_sha256"),
            })
            if finite is not True:
                problems.append(f"{seed} {cond} losses not marked finite")
            audit = summary.get("batch_audit") or {}
            if audit.get("iterations_logged") != 1500 or audit.get("batch_words_match_schedule") is not True:
                problems.append(f"{seed} {cond} batch audit failed: {audit}")
            for it in CKPTS:
                ck = ad / "checkpoints" / f"it{it:04d}" / "adapters.safetensors"
                if not ck.exists() or ck.stat().st_size == 0:
                    problems.append(f"missing checkpoint {ck.relative_to(P2B)}")
            for it in sorted(set(VALID_IT + FULL_IT)):
                for task in expected_tasks(cond, it):
                    path = P2B / "results" / seed / cond / f"it{it:04d}" / task / "raw.jsonl"
                    n_exp = expected_n(task, seed)
                    rec = {"seed": seed, "condition": cond, "iteration": it, "task": task,
                           "path": str(path.relative_to(P2B)), "expected": n_exp}
                    if not path.exists():
                        rec.update(lines=0, unique=0, bad=0, ok=False)
                        problems.append(f"missing {rec['path']}")
                        file_rows.append(rec)
                        continue
                    rows, bad = read_jsonl(path)
                    keys = [r.get("key") for r in rows]
                    ok = (not bad) and len(rows) == n_exp and len(set(keys)) == n_exp
                    rec.update(lines=len(rows), unique=len(set(keys)), bad=len(bad), ok=ok)
                    if not ok:
                        problems.append(f"incomplete {rec['path']}: lines={len(rows)} unique={len(set(keys))} bad={len(bad)} expected={n_exp}")
                    file_rows.append(rec)
                    for r in rows:
                        if r.get("invalid_token_ids"):
                            oov_rows.append({"seed": seed, "model": cond, "iteration": it, "task": task,
                                             "key": r.get("key"), "invalid_token_ids": r["invalid_token_ids"]})
        if len(set(init_hashes.values())) != 1:
            problems.append(f"{seed} LoRA init hashes differ across conditions: {init_hashes}")
        # Same seed must not share the s1 init.
        s1_hash = json.loads((P2A / "adapters/s1/sm_reduced/run_meta.json").read_text())["lora_init_sha256"]
        if init_hashes and next(iter(init_hashes.values())) == s1_hash:
            problems.append(f"{seed} LoRA init hash equals s1")

    # Cross-seed init hashes must differ.
    hashes = {}
    for row in train_rows:
        hashes.setdefault(row["lora_init_sha256"], set()).add(row["seed"])
    for h, seeds in hashes.items():
        if len(seeds) > 1:
            problems.append(f"init hash shared by seeds {sorted(seeds)}")

    pd.DataFrame(file_rows).to_csv(out / "file_completeness.csv", index=False)
    pd.DataFrame(train_rows).to_csv(out / "training_audit.csv", index=False)
    pd.DataFrame(oov_rows).to_csv(out / "oov_tokens.csv", index=False)
    report = {
        "n_expected_result_files": len(file_rows),
        "n_ok_result_files": int(sum(r["ok"] for r in file_rows)) if file_rows else 0,
        "n_oov_rows": len(oov_rows),
        "n_problems": len(problems),
        "problems": problems,
        "serious": bool(problems),
    }
    dumpj(report, out / "audit_report.json")
    print(json.dumps({k: report[k] for k in ("n_expected_result_files", "n_ok_result_files", "n_oov_rows", "n_problems")},
                     ensure_ascii=False))
    if problems:
        print("PROBLEMS")
        for p in problems[:40]:
            print("-", p)
        raise SystemExit(1)
    print("audit passed")


if __name__ == "__main__":
    main()
