"""Instruction-following control task summary -> phase2a/analysis/<seed>/if/{items.csv, summary.csv}."""

import argparse
import json
from pathlib import Path

import pandas as pd

from if_task import load_items, score
from p2a_common import P2A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-id", default="s1")
    ap.add_argument("--results-root", default=str(P2A / "results"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or P2A / f"analysis/{a.seed_id}/if")
    out.mkdir(parents=True, exist_ok=True)
    items = load_items()
    rows = []
    for f in sorted((Path(a.results_root) / a.seed_id).glob("*/it*/if/raw.jsonl")):
        model, it = f.parts[-4], int(f.parts[-3][2:])
        for r in {r["key"]: r for r in map(json.loads, open(f))}.values():
            s = score(items[r["key"]], r["response"])  # rescored from the raw text with the fixed scorer
            rows.append({"model": model, "iteration": it, "item": r["key"], "type": items[r["key"]]["type"],
                         **s, "truncated": r["truncated"], "generation_tokens": r["generation_tokens"],
                         "response": r["response"]})
    D = pd.DataFrame(rows)
    D.to_csv(out / "items.csv", index=False)
    g = D.groupby(["model", "iteration", "type"])[["relaxed_correct", "strict_correct", "format_ok"]].mean()
    tot = D.groupby(["model", "iteration"])[["relaxed_correct", "strict_correct", "format_ok"]].mean()
    tot["type"] = "all"
    S = pd.concat([g.reset_index(), tot.reset_index()])
    S["n"] = S.apply(lambda r: ((D.model == r.model) & (D.iteration == r.iteration) &
                                ((D.type == r.type) | (r.type == "all"))).sum(), axis=1)
    S.to_csv(out / "summary.csv", index=False)
    print(S[S.type == "all"].round(3).to_string())


if __name__ == "__main__":
    main()
