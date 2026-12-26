"""Phase 2A LoRA training with a fixed, condition-invariant presentation order.

  python phase2a/scripts/train.py --condition sm_reduced [--seed-id s1] [--iters N --out-root DIR]  (smoke)

Same model, LoRA layers, loss (mlx_lm default_loss), optimizer and compiled update step as mlx_lm.tuner.trainer.train,
but batches come from `fixed_order_batches`: example k of train.jsonl (already in presentation order) is at
position k, batch b of an epoch is positions 4b..4b+3, every epoch repeats the same order.
No length sorting, no batch reshuffling, no dropped examples. Every training batch is logged (batches.jsonl).

Each condition starts from the untrained base model with LoRA initialised from the seed's `lora_init`.
Resume: every `resume_state_every` iterations adapter + Adam state are written (LoRA dropout is 0, so the
RNG is not used after initialisation); re-running the same command
continues from the last saved state (the data position is a function of the iteration number).
"""

import argparse
import json
import math
import time
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pandas as pd
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.tuner.datasets import CacheDataset, ChatDataset
from mlx_lm.tuner.trainer import default_loss, evaluate
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.utils import load, maybe_set_recommended_wired_limit

from p2a_common import DATA, P2A, common, dumpj, exp_cfg, load_cfg

PAD_TO = 32


def make_batch(dataset, idx, max_seq_length):
    """Identical padding/truncation to mlx_lm.tuner.trainer.iterate_batches."""
    items = [dataset[j] for j in idx]
    toks, offsets = zip(*items)
    lengths = [len(t) for t in toks]
    width = min(1 + PAD_TO * ((max(lengths) + PAD_TO - 1) // PAD_TO), max_seq_length)
    arr = np.zeros((len(idx), width), np.int32)
    for j, t in enumerate(toks):
        L = min(lengths[j], max_seq_length)
        arr[j, :L] = t[:L]
        lengths[j] = L
    return mx.array(arr), mx.array(list(zip(offsets, lengths))), lengths, list(offsets), width


def sequential_batches(dataset, batch_size, max_seq_length, loop=False, seed=None, comm_group=None):
    """Used for validation loss: positions in file order, every example exactly once."""
    n = len(dataset)
    assert n % batch_size == 0
    for s in range(0, n, batch_size):
        b, l, *_ = make_batch(dataset, range(s, s + batch_size), max_seq_length)
        yield b, l


def load_chat(path, tokenizer):
    data = [json.loads(l) for l in open(path)]
    return CacheDataset(ChatDataset(data, tokenizer, mask_prompt=True)), data


def save_adapter(model, path):
    mx.save_safetensors(str(path), dict(tree_flatten(model.trainable_parameters())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True)
    ap.add_argument("--seed-id", default="s1")
    ap.add_argument("--iters", type=int, help="override (smoke tests only)")
    ap.add_argument("--checkpoints", type=int, nargs="*", help="override (smoke tests only)")
    ap.add_argument("--val-at", type=int, nargs="*", help="override (smoke tests only)")
    ap.add_argument("--valid-limit", type=int, help="first N validation examples (smoke tests only)")
    ap.add_argument("--resume-every", type=int, help="override (smoke tests only)")
    ap.add_argument("--stop-after", type=int, help="simulate an interruption after this iteration (smoke tests)")
    ap.add_argument("--out-root", default=str(P2A / "adapters"))
    a = ap.parse_args()

    cfg = load_cfg()
    lc = dict(cfg["lora"])
    iters = a.iters or lc["iters"]
    ckpts = a.checkpoints if a.checkpoints is not None else lc["checkpoints"]
    val_at = set(a.val_at if a.val_at is not None else lc["val_loss_at"])
    resume_every = a.resume_every or lc["resume_state_every"]
    seeds = cfg["training_seeds"][a.seed_id]
    if lc["lora_parameters"]["dropout"] != 0:
        raise SystemExit("resume assumes LoRA dropout 0 (no RNG use after initialisation)")
    from pathlib import Path
    out = Path(a.out_root) / a.seed_id / a.condition
    out.mkdir(parents=True, exist_ok=True)
    if (out / "train_summary.json").exists():
        print(f"{out} already finished; nothing to do.")
        return
    data_dir = DATA / "lora" / a.seed_id / a.condition
    ecfg = exp_cfg(cfg)
    model_path = common.resolve_model_path(ecfg["model"]["repo_id"], ecfg["model"]["revision"])

    run_cfg = {"condition": a.condition, "seed_id": a.seed_id, "seeds": seeds, "lora": lc, "iters": iters,
               "checkpoints": ckpts, "val_loss_at": sorted(val_at), "valid_limit": a.valid_limit,
               "model": ecfg["model"], "model_path": model_path,
               "data_sha256": {p.name: common.sha256_file(p) for p in sorted(data_dir.glob("*.jsonl"))},
               "prompt_file": cfg["conditions"][a.condition]["prompt"]}
    meta_path = out / "run_meta.json"
    state_path = out / "resume_state.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old["run_config"] != json.loads(json.dumps(run_cfg)):
            raise SystemExit(f"{meta_path} has a different configuration; refusing to resume.")
        if not state_path.exists():
            raise SystemExit(f"{out} has run_meta.json but no resume state; delete the directory to restart.")
    log = open(out / "train.log", "a")

    def say(msg):
        line = f"[{common.now_utc()}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    t_total = time.perf_counter()
    mx.reset_peak_memory()
    model, tokenizer = load(model_path)
    train_set, train_raw = load_chat(data_dir / "train.jsonl", tokenizer)
    valid_set, _ = load_chat(data_dir / "valid.jsonl", tokenizer)
    if a.valid_limit:
        valid_set = CacheDataset(ChatDataset([json.loads(l) for l in open(data_dir / "valid.jsonl")][:a.valid_limit],
                                             tokenizer, mask_prompt=True))
    order = pd.read_csv(DATA / f"order/presentation_order_{a.seed_id}.csv")
    words = order.word.tolist()
    for k in (0, len(words) // 2, len(words) - 1):  # train.jsonl is in presentation order
        assert f"\n\n{words[k]}\n\n" in train_raw[k]["messages"][0]["content"], k
    bs = lc["batch_size"]
    n = len(train_set)
    n_batches = n // bs
    assert n % bs == 0, "every example must be in a batch"

    # --- LoRA init exactly as mlx_lm.lora.train_model
    mx.random.seed(seeds["lora_init"])
    model.freeze()
    linear_to_lora_layers(model, lc["num_layers"], lc["lora_parameters"], use_dora=False)
    adapter_cfg = {"fine_tune_type": "lora", "num_layers": lc["num_layers"], "lora_parameters": lc["lora_parameters"],
                   "model": model_path, "seed": seeds["lora_init"], "batch_size": bs,
                   "learning_rate": lc["learning_rate"], "iters": iters, "mask_prompt": True,
                   "max_seq_length": lc["max_seq_length"], "lr_schedule": None, "optimizer": "adam"}
    (out / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=4))
    n_trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    init_sha = None

    opt = optim.Adam(learning_rate=lc["learning_rate"])
    start_it = 0
    if state_path.exists():
        st = json.loads(state_path.read_text())
        start_it = st["iteration"]
        model.load_weights(str(out / "resume_adapters.safetensors"), strict=False)
        loaded = mx.load(str(out / "resume_optimizer.safetensors"))
        opt.state = tree_unflatten(list(loaded.items()))
        opt.init(model.trainable_parameters())  # keeps the loaded moments, only marks the state initialised
        assert {k for k, _ in tree_flatten(opt.state)} == set(loaded)
        meta = json.loads(meta_path.read_text())
        meta.setdefault("resumed", []).append({"from_iteration": start_it, "utc": common.now_utc()})
        dumpj(meta, meta_path)
        say(f"RESUME from iteration {start_it}")
    else:
        save_adapter(model, out / "init_adapters.safetensors")
        init_sha = common.sha256_file(out / "init_adapters.safetensors")
        meta = {"started_at_utc": common.now_utc(), "run_config": run_cfg, "n_trainable_parameters": int(n_trainable),
                "lora_init_sha256": init_sha, "git": common.git_commit(),
                "mlx_lm_reference": "mlx_lm 0.32.2 tuner.trainer.train step/loss; custom fixed-order batches"}
        dumpj(meta, meta_path)
        for f in ("metrics.jsonl", "batches.jsonl"):
            (out / f).unlink(missing_ok=True)
        say(f"START {a.condition} seed={a.seed_id} iters={iters} n_train={n} n_valid={len(valid_set)} "
            f"trainable={n_trainable}")

    maybe_set_recommended_wired_limit()
    loss_vg = nn.value_and_grad(model, default_loss)
    state = [model.state, opt.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(batch, lengths):
        (lvalue, toks), grad = loss_vg(model, batch, lengths)
        opt.update(model, grad)
        return lvalue, toks

    def metric(rec):
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    def run_val(it):
        tic = time.perf_counter()
        vl = evaluate(model=model, dataset=valid_set, batch_size=bs, num_batches=-1,
                      max_seq_length=lc["max_seq_length"], iterate_batches=sequential_batches)
        model.train()
        dt = time.perf_counter() - tic
        metric({"kind": "val", "iteration": it, "val_loss": vl, "val_time": dt, "utc": common.now_utc()})
        say(f"it {it}: val_loss={vl:.4f} ({dt:.1f}s)")
        if not math.isfinite(vl):
            raise SystemExit(f"non-finite validation loss at iteration {it}")

    model.train()
    if start_it == 0 and 0 in val_at:
        run_val(0)
    losses, ntoks, steps, ttime, trained_tokens = 0.0, 0, 0, 0.0, 0
    blog = open(out / "batches.jsonl", "a")
    for it in range(start_it + 1, iters + 1):
        b = (it - 1) % n_batches
        idx = list(range(b * bs, (b + 1) * bs))
        batch, lens, lengths, offsets, width = make_batch(train_set, idx, lc["max_seq_length"])
        tic = time.perf_counter()
        lv, tk = step(batch, lens)
        mx.eval(state, lv, tk)
        ttime += time.perf_counter() - tic
        lvf, tkf = lv.item(), int(tk.item())
        if not math.isfinite(lvf):
            raise SystemExit(f"non-finite training loss at iteration {it}")
        losses += lvf
        ntoks += tkf
        steps += 1
        blog.write(json.dumps({"iteration": it, "epoch": (it - 1) // n_batches + 1, "batch_in_epoch": b,
                               "positions": idx, "words": [words[j] for j in idx], "lengths": lengths,
                               "offsets": offsets, "padded_width": width, "loss_targets": tkf,
                               "loss": lvf}) + "\n")
        blog.flush()
        if it % lc["steps_per_report"] == 0 or it == iters:
            trained_tokens += ntoks
            rec = {"kind": "train", "iteration": it, "train_loss": losses / steps, "learning_rate": lc["learning_rate"],
                   "iterations_per_second": steps / ttime, "tokens_per_second": ntoks / ttime,
                   "trained_tokens_window": ntoks, "steps_window": steps, "step_seconds_window": ttime,
                   "peak_memory_gb": mx.get_peak_memory() / 1e9,
                   "utc": common.now_utc()}
            metric(rec)
            say(f"it {it}: train_loss={rec['train_loss']:.4f} it/s={rec['iterations_per_second']:.3f} "
                f"tok/s={rec['tokens_per_second']:.1f} peak={rec['peak_memory_gb']:.2f}GB")
            losses, ntoks, steps, ttime = 0.0, 0, 0, 0.0
        if it in ckpts:
            p = out / f"{it:07d}_adapters.safetensors"
            save_adapter(model, p)
            d = out / "checkpoints" / f"it{it:04d}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "adapter_config.json").write_text((out / "adapter_config.json").read_text())
            link = d / "adapters.safetensors"
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(Path("../..") / p.name)
            metric({"kind": "checkpoint", "iteration": it, "file": p.name, "sha256": common.sha256_file(p),
                    "bytes": p.stat().st_size, "utc": common.now_utc()})
        if it in val_at:
            run_val(it)
        if it % resume_every == 0 or it == iters or it == a.stop_after:
            save_adapter(model, out / "resume_adapters.safetensors")
            mx.save_safetensors(str(out / "resume_optimizer.safetensors"), dict(tree_flatten(opt.state)))
            dumpj({"iteration": it, "utc": common.now_utc()}, state_path)
        if a.stop_after and it == a.stop_after:
            say(f"simulated interruption after iteration {it}")
            return
    blog.close()
    save_adapter(model, out / "adapters.safetensors")

    # --- audits from the batch log
    B = [json.loads(l) for l in open(out / "batches.jsonl")]
    B = list({r["iteration"]: r for r in B}.values())
    use = np.zeros(n, int)
    for r in B:
        use[r["positions"]] += 1
    sched = pd.read_csv(DATA / f"order/batch_schedule_{a.seed_id}.csv")
    sched = sched[sched.iteration <= iters]
    audit = {"iterations_logged": len(B), "iterations_expected": iters,
             "iterations_contiguous": sorted(r["iteration"] for r in B) == list(range(1, iters + 1)),
             "batch_words_match_schedule": all("|".join(r["words"]) == w for r, w in
                                               zip(sorted(B, key=lambda r: r["iteration"]), sched.words)),
             "uses_per_example_min_max": [int(use.min()), int(use.max())],
             "expected_uses_per_example": iters / n_batches,
             "examples_never_used": int((use == 0).sum()),
             "max_padded_width": max(r["padded_width"] for r in B),
             "any_truncation": any(max(r["lengths"]) > lc["max_seq_length"] for r in B),
             "loss_targets_total": int(sum(r["loss_targets"] for r in B))}
    dumpj(audit, out / "batch_audit.json")
    M = [json.loads(l) for l in open(out / "metrics.jsonl")]
    tr = [m for m in M if m["kind"] == "train"]
    va = [m for m in M if m["kind"] == "val"]
    summ = {"finished_at_utc": common.now_utc(),
            "total_seconds_this_session": time.perf_counter() - t_total,
            "train_step_seconds": float(sum(m["step_seconds_window"] for m in tr)),
            "wall_seconds_since_start_incl_interruptions": (
                pd.Timestamp(common.now_utc()) - pd.Timestamp(json.loads(meta_path.read_text())["started_at_utc"])
            ).total_seconds(),
            "val_seconds_total": float(sum(m["val_time"] for m in va)),
            "mean_iterations_per_second": float(np.mean([m["iterations_per_second"] for m in tr])),
            "mean_tokens_per_second": float(np.mean([m["tokens_per_second"] for m in tr])),
            "peak_memory_gb": float(max(m["peak_memory_gb"] for m in tr)),
            "val_losses": {m["iteration"]: m["val_loss"] for m in va},
            "final_train_loss": tr[-1]["train_loss"], "all_losses_finite": True,
            "resumed": json.loads(meta_path.read_text()).get("resumed", []),
            "checkpoints": {m["iteration"]: {"file": m["file"], "sha256": m["sha256"], "bytes": m["bytes"]}
                            for m in M if m["kind"] == "checkpoint"},
            "batch_audit": audit}
    dumpj(summ, out / "train_summary.json")
    say(f"DONE {a.condition}: {json.dumps(audit)}")


if __name__ == "__main__":
    main()
