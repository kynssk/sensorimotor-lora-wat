"""2×2 Baseline rating audit: (old/new Test words) × (old/new SM prompt). No LoRA.

Reusable cells are not re-run:
  old_test × old_prompt  -> results/baseline/rating/main (pilot)
  new_test × new_prompt  -> phase2a/results/s1/baseline/it0000/rating__sm11__{valid,test}

New runs (untrained base model only):
  old_test × new_prompt
  new_test × old_prompt

Outputs: phase2a2/results/baseline_rating_audit/<cell>/...
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from p2a2_common import P2A, P2A2, ROOT, SM11, common, dumpj

CELLS = {
    "old_test__old_prompt": {
        "reuse": ROOT / "results/baseline/rating/main",
        "words_source": "pilot_parsed",
        "prompt": "prompts/rating_v1.txt",
    },
    "new_test__new_prompt": {
        "reuse": P2A / "results/s1/baseline/it0000/rating__sm11__test",
        "words_source": "phase2a_test",
        "prompt": "phase2a/prompts/train/sensorimotor_full_v2.txt",
    },
    "old_test__new_prompt": {
        "reuse": None,
        "words_source": "pilot_test",
        "prompt": "phase2a/prompts/train/sensorimotor_full_v2.txt",
    },
    "new_test__old_prompt": {
        "reuse": None,
        "words_source": "phase2a_test",
        "prompt": "prompts/rating_v1.txt",
    },
}


def load_words(source):
    if source == "pilot_test":
        df = pd.read_csv(ROOT / "data/processed/splits/test.csv", keep_default_na=False)
        # pilot uses word_shown; human dims are column names
        return df
    if source == "phase2a_test":
        df = pd.read_csv(P2A / "data/splits/test.csv", keep_default_na=False)
        return df
    raise ValueError(source)


def human_for(word, source_df):
    row = source_df[source_df.word.str.upper() == word.upper()].iloc[0]
    return {d: float(row[d]) for d in SM11}


def metrics_from_records(recs, humans):
    rows = []
    for r in recs:
        h = humans[r["word"]]
        for d in SM11:
            rows.append({"word": r["word"], "dim": d, "pred": r["values"].get(d), "human": h[d],
                         "strict_format": r.get("strict_format"), "truncated": r.get("truncated")})
    L = pd.DataFrame(rows)
    per, zeros = [], []
    for d, g in L.groupby("dim"):
        v = g.dropna(subset=["pred"])
        x, y = v.pred.to_numpy(float), v.human.to_numpy(float)
        per.append({"dim": d, "n_valid": len(v), "mae": np.mean(np.abs(x - y)),
                    "rmse": np.sqrt(np.mean((x - y) ** 2)),
                    "pearson": float(stats.pearsonr(x, y)[0]) if len(v) > 3 and x.std() and y.std() else np.nan,
                    "spearman": float(stats.spearmanr(x, y)[0]) if len(v) > 3 and x.std() and y.std() else np.nan,
                    "zero_rate": float(np.mean(x == 0)), "pred_mean": x.mean(), "pred_sd": x.std(ddof=1)})
        zeros.append(float(np.mean(x == 0)))
    P = pd.DataFrame(per)
    all_zero = L.groupby("word").apply(lambda g: (g.pred == 0).all()).mean()
    return {
        "n_items": int(L.word.nunique()),
        "mean_dim_pearson": float(P.pearson.mean()),
        "mean_dim_spearman": float(P.spearman.mean()),
        "mae": float(np.mean(np.abs(L.dropna(subset=["pred"]).pred - L.dropna(subset=["pred"]).human))),
        "rmse": float(np.sqrt(np.mean((L.dropna(subset=["pred"]).pred - L.dropna(subset=["pred"]).human) ** 2))),
        "zero_rate_cells": float(np.mean(zeros)),
        "prop_all_zero_items": float(all_zero),
        "strict_format_rate": float(np.mean([r.get("strict_format", False) for r in recs])),
        "per_dim": P.to_dict("records"),
    }, L


def parse_pilot_parsed(path):
    df = pd.read_csv(path / "parsed.csv")
    recs = []
    for _, r in df.iterrows():
        vals = {d: (float(r[f"{d}_model"]) if pd.notna(r[f"{d}_model"]) else None) for d in SM11}
        recs.append({"word": r.word, "values": vals, "strict_format": bool(r.strict_format),
                     "truncated": bool(r.truncated)})
    humans = {r.word: {d: float(r[f"{d}_human"]) for d in SM11} for _, r in df.iterrows()}
    return recs, humans


def parse_p2a_raw(path, words_df):
    recs = []
    for l in open(path / "raw.jsonl"):
        r = json.loads(l)
        recs.append({"word": r["key"], "values": r["values"], "strict_format": r["strict_format"],
                     "truncated": r["truncated"], "response": r["response"]})
    humans = {w: human_for(w, words_df) for w in words_df.word}
    return recs, humans


def run_cell(name, cfg, limit=None):
    out = P2A2 / "results/baseline_rating_audit" / name
    out.mkdir(parents=True, exist_ok=True)
    prompt_path = cfg["prompt"]
    template = common.read_prompt(prompt_path)
    gen = {"temperature": 0.0, "top_p": 0.0, "top_k": 0, "min_p": 0.0, "max_tokens": 200, "seed": 20261130}

    if cfg["reuse"] is not None:
        if cfg["words_source"] == "pilot_parsed":
            recs, humans = parse_pilot_parsed(cfg["reuse"])
            words_df = pd.read_csv(ROOT / "data/processed/splits/test.csv", keep_default_na=False)
        else:
            words_df = load_words("phase2a_test")
            recs, humans = parse_p2a_raw(cfg["reuse"], words_df)
        meta = {"cell": name, "reused_from": str(cfg["reuse"]), "prompt": prompt_path,
                "prompt_sha256": common.sha256_text(template), "generation": gen,
                "n_items": len(recs), "note": "existing baseline outputs reused; not re-run"}
        dumpj(meta, out / "run_meta.json")
        # write a thin raw pointer file
        with open(out / "raw.jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps({"key": r["word"], "values": r["values"], "strict_format": r["strict_format"],
                                    "truncated": r["truncated"], "reused": True}) + "\n")
    else:
        words_df = load_words(cfg["words_source"])
        if limit:
            words_df = words_df.head(limit)
        store = common.ResumableJSONL(out / "raw.jsonl", "key")
        meta = {"cell": name, "reused_from": None, "prompt": prompt_path,
                "prompt_sha256": common.sha256_text(template), "generation": gen,
                "words": words_df.word.tolist(), "model": common.load_experiment_config()["model"],
                "started_at_utc": common.now_utc()}
        common.check_or_write_run_meta(out / "run_meta.json", meta,
                                       ["cell", "prompt_sha256", "generation", "words"])
        todo = words_df[~words_df.word.isin(store.done)]
        if len(todo):
            import yaml
            cfg_exp = common.load_experiment_config()
            model, tokenizer, _ = common.load_model(cfg_exp, None)
            t0 = time.perf_counter()
            for k, row in enumerate(todo.itertuples()):
                idx = int(words_df.index[words_df.word == row.word][0])
                shown = getattr(row, "word_shown", row.word.upper())
                if not str(shown).isupper():
                    shown = str(row.word).upper()
                prompt = common.render_rating_prompt(template, shown)
                outg = common.generate_one(model, tokenizer, common.user_messages(prompt),
                                           max_tokens=gen["max_tokens"], temperature=0.0, top_p=0.0,
                                           top_k=0, min_p=0.0, seed=gen["seed"] + idx)
                vals, parsed = common.parse_rating_response(outg["response"], SM11, 0, 5)
                store.write({"key": row.word, "word": row.word, "item_index": idx, "seed": gen["seed"] + idx,
                             **outg, "values": vals, **parsed, "truncated": outg["finish_reason"] == "length",
                             "timestamp_utc": common.now_utc()})
                if k % 20 == 0:
                    print(f"[{name}] {k+1}/{len(todo)} {row.word} zeros={sum(1 for d in SM11 if vals[d]==0)}",
                          flush=True)
            print(f"[{name}] done in {time.perf_counter()-t0:.0f}s", flush=True)
        recs = []
        for r in store.read_all():
            recs.append({"word": r["key"], "values": r["values"], "strict_format": r["strict_format"],
                         "truncated": r["truncated"]})
        humans = {w: human_for(w, words_df) for w in words_df.word}

    summ, L = metrics_from_records(recs, humans)
    L.to_csv(out / "items_long.csv", index=False)
    dumpj(summ, out / "summary.json")
    pd.DataFrame(summ["per_dim"]).to_csv(out / "metrics_per_dim.csv", index=False)
    print(name, {k: summ[k] for k in summ if k != "per_dim"})
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="*", default=list(CELLS))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    (P2A2 / "analysis/rating_audit").mkdir(parents=True, exist_ok=True)
    results = {}
    for name in a.cells:
        results[name] = run_cell(name, CELLS[name], a.limit)
    rows = [{"cell": k, **{kk: vv for kk, vv in v.items() if kk != "per_dim"}} for k, v in results.items()]
    pd.DataFrame(rows).to_csv(P2A2 / "analysis/rating_audit/cell_summaries.csv", index=False)
    dumpj(results, P2A2 / "analysis/rating_audit/cell_summaries.json")


if __name__ == "__main__":
    main()
