"""Pre-training audit summary -> phase2a/data/audit/prerun_audit.json (run after prepare_data.py and the smoke test)."""

import importlib.metadata as md
import json
import platform
import shutil
import subprocess

import pandas as pd

from p2a_common import CONDITIONS, DATA, P2A, ROOT, common, dumpj, exp_cfg, load_cfg


def main():
    cfg = load_cfg()
    ecfg = exp_cfg(cfg)
    import mlx.core as mx
    a = {"created_at_utc": common.now_utc()}
    a["model"] = {**ecfg["model"], "snapshot": common.resolve_model_path(ecfg["model"]["repo_id"],
                                                                         ecfg["model"]["revision"])}
    a["environment"] = {"python": platform.python_version(), "platform": platform.platform(),
                        "packages": {p: md.version(p) for p in ["mlx", "mlx-metal", "mlx-lm", "transformers",
                                                                 "tokenizers", "numpy", "pandas", "scipy",
                                                                 "matplotlib", "safetensors"]},
                        "metal_available": mx.metal.is_available(), "default_device": str(mx.default_device()),
                        "device_info": mx.device_info() if hasattr(mx, "device_info") else None,
                        "sysctl_cpu": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                                     capture_output=True, text=True).stdout.strip()}
    du = shutil.disk_usage(ROOT)
    a["disk_free_gb"] = round(du.free / 1e9, 1)
    a["expected_adapter_storage_gb"] = round(6 * 7 * 28.1e6 / 1e9 + 6 * 3 * 28.1e6 / 1e9, 2)
    leak = json.loads((DATA / "audit/leak_audit_summary.json").read_text())
    la = pd.read_csv(DATA / "audit/leak_audit.csv")
    fin = la[(la.stage == "final") & la.split.isin(["valid", "test"]) & la.word_level_use]
    a["leak_audit"] = {"n_replaced": leak["n_replaced"], "final_valid_test_word_level_overlaps": int(fin.n_overlap.sum())}
    sp = {s: set(pd.read_csv(DATA / f"splits/{s}.csv").word) for s in ("train", "valid", "test")}
    a["splits"] = {s: len(v) for s, v in sp.items()}
    a["split_overlaps"] = {"train_valid": len(sp["train"] & sp["valid"]), "train_test": len(sp["train"] & sp["test"]),
                           "valid_test": len(sp["valid"] & sp["test"])}
    wat = pd.read_csv(ROOT / "configs/wat_word_family.csv")
    excl = set(wat.loc[wat.decision == "exclude", "word"])
    a["wat_family_in_splits"] = sorted(excl & (sp["train"] | sp["valid"] | sp["test"]))
    order = pd.read_csv(DATA / "order/presentation_order_s1.csv")
    sched = pd.read_csv(DATA / "order/batch_schedule_s1.csv")
    a["presentation"] = {"n_positions": len(order), "unique_words": int(order.word.nunique()),
                         "blocks": order.groupby("block").size().to_dict(), "n_batches_per_epoch": int(order.batch_in_epoch.nunique()),
                         "schedule_iterations": len(sched),
                         "epochs_identical": bool((sched[sched.epoch == 1].words.values == sched[sched.epoch == 2].words.values).all()
                                                  and (sched[sched.epoch == 1].words.values == sched[sched.epoch == 3].words.values).all())}
    same = {}
    import json as _j
    ref = [_j.loads(l)["messages"][0]["content"].split("\n\n")[2] for l in open(DATA / "lora/s1/sm_full/train.jsonl")]
    for c in CONDITIONS:
        w = [_j.loads(l)["messages"][0]["content"].split("\n\n")[2] for l in open(DATA / f"lora/s1/{c}/train.jsonl")]
        same[c] = w == ref and w == order.word.tolist()
    a["same_word_order_all_conditions"] = same
    a["shuffle"] = json.loads((DATA / "shuffle/shuffle_checks_s1.json").read_text())
    a["scaling"] = json.loads((DATA / "splits/scaling_params.json").read_text())
    a["prompts_sha256"] = {c: common.sha256_file(ROOT / cfg["conditions"][c]["prompt"]) for c in CONDITIONS}
    a["prompts_identical_to_phase1b2"] = all(
        common.sha256_file(ROOT / cfg["conditions"][c]["prompt"]) ==
        common.sha256_file(ROOT / "phase1b2/prompts" / (ROOT / cfg["conditions"][c]["prompt"]).name) for c in CONDITIONS)
    a["tokens"] = pd.read_csv(DATA / "tokens/token_summary_by_condition.csv", index_col=0).round(2).to_dict("index")
    sm = P2A / "smoke"
    res = {}
    for c in CONDITIONS:
        s = json.loads((sm / f"adapters/s1/{c}/train_summary.json").read_text())
        res[c] = {"batch_audit": s["batch_audit"], "it_per_s": s["mean_iterations_per_second"],
                  "peak_memory_gb": s["peak_memory_gb"], "val_losses": s["val_losses"]}
    a["smoke_training"] = res
    a["smoke_resume_test"] = {"description": "8 iterations continuous vs interrupted after 4 + resumed; "
                                             "adapters at it4 and it8 identical (max |diff| = 0), batch logs identical, "
                                             "val loss identical", "dirs": ["phase2a/smoke/adapters_resume/continuous",
                                                                             "phase2a/smoke/adapters_resume/interrupted2"]}
    a["smoke_baseline_wat_matches_pilot_baseline"] = "trials 0-2 identical responses to results/baseline/wat/main_v2"
    a["smoke_adapters_not_used_in_main"] = True
    dumpj(a, DATA / "audit/prerun_audit.json")
    print(json.dumps({k: a[k] for k in ("disk_free_gb", "leak_audit", "split_overlaps", "wat_family_in_splits",
                                        "same_word_order_all_conditions", "prompts_identical_to_phase1b2")}, indent=1))


if __name__ == "__main__":
    main()
