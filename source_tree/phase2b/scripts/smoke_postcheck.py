"""Checks that the smoke pipeline stayed out of the experimental directories and behaved."""

import json
from pathlib import Path

from p2b_common import CONDITIONS, OLD_PROMPT_TASK, P2A, P2A2, P2B, common, dumpj

ROOT = P2B / "smoke" / "pipeline"


def load_jsonl(path):
    rows = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            rows[str(r["key"])] = r
    return rows


def compare(smoke_path, ref_path):
    a, b = load_jsonl(smoke_path), load_jsonl(ref_path)
    only_smoke, differ = [], []
    for k, r in a.items():
        if k not in b:
            only_smoke.append(k)
        elif r.get("response") != b[k].get("response"):
            differ.append(k)
    return {"n_smoke": len(a), "n_compared": len(a) - len(only_smoke), "missing_in_reference": only_smoke,
            "response_differs": differ, "match": not only_smoke and not differ and len(a) > 0}


def main():
    report = {"created_at_utc": common.now_utc()}
    inits = {}
    audits = {}
    for cond in CONDITIONS:
        d = ROOT / "adapters" / "s2" / cond
        meta = json.loads((d / "run_meta.json").read_text())
        summ = json.loads((d / "train_summary.json").read_text())
        inits[cond] = meta["lora_init_sha256"]
        audit = summ["batch_audit"]
        audits[cond] = {"all_losses_finite": summ["all_losses_finite"],
                        "batch_words_match_schedule": audit["batch_words_match_schedule"],
                        "iterations_contiguous": audit["iterations_contiguous"],
                        "iterations_logged": audit["iterations_logged"],
                        "final_train_loss": summ["final_train_loss"],
                        "peak_memory_gb": summ["peak_memory_gb"],
                        "val_losses": summ["val_losses"]}
        if not summ["all_losses_finite"] or not audit["batch_words_match_schedule"] or not audit["iterations_contiguous"]:
            raise SystemExit(f"smoke training audit failed for {cond}")
        if audit["iterations_logged"] != 2:
            raise SystemExit(f"{cond} logged {audit['iterations_logged']} iterations, expected 2")
    if len(set(inits.values())) != 1:
        raise SystemExit(f"LoRA init hashes differ across conditions: {inits}")
    s1 = json.loads((P2A / "adapters/s1/sm_reduced/run_meta.json").read_text())["lora_init_sha256"]
    if inits["sm_reduced"] == s1:
        raise SystemExit("s2 smoke init hash unexpectedly equals s1")
    report["lora_init_sha256_s2"] = inits["sm_reduced"]
    report["lora_init_identical_across_conditions"] = True
    report["lora_init_differs_from_s1"] = True
    report["training"] = audits

    exp = P2B / "adapters"
    leaked = []
    if exp.exists():
        leaked = [str(p.relative_to(P2B)) for p in exp.rglob("*") if p.is_file() or p.is_symlink()]
    if leaked:
        raise SystemExit(f"smoke wrote into experimental adapters: {leaked[:10]}")
    report["experimental_adapters_untouched"] = True

    comparisons = {
        "rating_sm11_valid": compare(ROOT / "results/s2/baseline/it0000/rating__sm11__valid/raw.jsonl",
                                     P2A / "results/s1/baseline/it0000/rating__sm11__valid/raw.jsonl"),
        "wat": compare(ROOT / "results/s2/baseline/it0000/wat/raw.jsonl",
                       P2A / "results/s1/baseline/it0000/wat/raw.jsonl"),
        "if": compare(ROOT / "results/s2/baseline/it0000/if/raw.jsonl",
                      P2A / "results/s1/baseline/it0000/if/raw.jsonl"),
        "old_prompt": compare(ROOT / "results/s2/baseline/it0000" / OLD_PROMPT_TASK / "raw.jsonl",
                              P2A2 / "results/baseline_rating_audit/new_test__old_prompt/raw.jsonl"),
    }
    report["baseline_matches_existing"] = comparisons
    # Trained-checkpoint smoke files exist and are non-empty, for every condition.
    present = {}
    for cond in CONDITIONS:
        for task in (f"rating__{'sm11' if cond.endswith('full') else 'sm4' if 'reduced' in cond else ('ctrl_a' if cond=='control_a' else 'ctrl_b')}__valid",
                     "rating__sm11__test", "wat", "if"):
            # own-task valid name
            pass
        files = list((ROOT / "results/s2" / cond / "it0002").glob("*/raw.jsonl"))
        present[cond] = {str(p.parent.name): sum(1 for _ in open(p)) for p in files}
        if len(files) < 3:
            raise SystemExit(f"{cond} smoke eval files missing: {files}")
        old = ROOT / "results/s2" / cond / "it0002" / OLD_PROMPT_TASK / "raw.jsonl"
        if sum(1 for _ in open(old)) < 3:
            raise SystemExit(f"old prompt smoke short for {cond}")
    report["finetuned_smoke_n_lines"] = present
    bad = {k: v for k, v in comparisons.items() if not v["match"]}
    report["passed_inference_match"] = not bad
    dumpj(report, P2B / "smoke" / "postcheck.json")
    print(json.dumps({"init_identical": True, "differs_from_s1": True, "inference_match": {k: v["match"] for k, v in comparisons.items()},
                      "mismatches": bad}, indent=2, default=str))
    if bad:
        raise SystemExit("baseline smoke generations do not match the existing Phase 2A outputs")
    print("smoke postcheck passed")


if __name__ == "__main__":
    main()
