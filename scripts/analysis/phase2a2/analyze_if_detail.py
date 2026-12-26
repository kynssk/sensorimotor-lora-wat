"""Phase 2A.2 instruction-following detailed analysis (reads phase2a IF raw + items)."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from p2a2_common import P2A, P2A2, ROOT
import sys
sys.path.insert(0, str(P2A / "scripts"))
from if_task import load_items, score, NUM  # noqa: E402

TYPES = ["coord_copy", "coord_describe", "range_number", "multi_item"]


def classify_errors(item, text, sc):
    """Typology of failures (not mutually exclusive flags)."""
    t, ans = item["type"], item["answer"]
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    flags = {"numeric_error": False, "format_only_error": False, "missing_item": False,
             "out_of_range": False, "extra_text": False, "identical_repeat": False,
             "signed_errors": [], "abs_errors": []}
    if sc["relaxed_correct"]:
        flags["extra_text"] = not sc["strict_correct"]
        return flags
    if t in ("coord_copy", "coord_describe"):
        for lab, (x, y) in ans.items():
            pat = re.compile(rf"(?<![A-Za-z]){lab}\s*\**\s*:\s*\**\s*\(\s*({NUM})\s*,\s*({NUM})\s*\)", re.I)
            hits = [(float(a), float(b)) for a, b in pat.findall(text)]
            distinct = sorted(set(hits))
            if not hits:
                flags["missing_item"] = True
            elif len(distinct) > 1:
                flags["identical_repeat"] = False
                flags["numeric_error"] = True  # conflicting
            else:
                if len(hits) > 1:
                    flags["identical_repeat"] = True
                px, py = distinct[0]
                flags["signed_errors"] += [px - x, py - y]
                flags["abs_errors"] += [abs(px - x), abs(py - y)]
                if (px, py) != (float(x), float(y)):
                    flags["numeric_error"] = True
                if abs(px) > 10 or abs(py) > 10:
                    flags["out_of_range"] = True
        # format-only: all values present and correct somewhere but not strict
        if not flags["missing_item"] and not flags["numeric_error"] and sc["format_ok"]:
            flags["format_only_error"] = True
        if len(lines) > len(ans) or any(not re.search(r":\s*\(", l) for l in lines if l):
            # crude extra-text detector
            ok_lines = sum(1 for l in lines if re.search(rf"[A-Za-z]+\s*:\s*\(", l))
            if len(lines) > ok_lines:
                flags["extra_text"] = True
    elif t == "range_number":
        nums = re.findall(NUM, text)
        if not nums:
            flags["missing_item"] = True
        else:
            n = float(nums[0])
            # target for signed error: midpoint of range (descriptive)
            mid = (ans["lo"] + ans["hi"]) / 2
            flags["signed_errors"].append(n - mid)
            flags["abs_errors"].append(min(abs(n - ans["lo"]), abs(n - ans["hi"]), 0) if ans["lo"] <= n <= ans["hi"]
                                       else min(abs(n - ans["lo"]), abs(n - ans["hi"])))
            if not (ans["lo"] <= n <= ans["hi"]):
                flags["out_of_range"] = True
                flags["numeric_error"] = True
            elif len(set(nums)) != 1 or (ans["decimals"] == 0 and "." in nums[0]) or \
                    (ans["decimals"] == 2 and not re.match(r"^[-+]?\d+\.\d{2}$", nums[0])):
                flags["format_only_error"] = True
            if len(lines) > 1 or (lines and lines[0] != nums[0] and not re.match(NUM + r"$", lines[0])):
                flags["extra_text"] = len(lines) > 1 or bool(re.search(r"[A-Za-z]", text))
    else:  # multi_item
        for lab, v in ans.items():
            hits = [float(x) for x in re.findall(rf"(?<![A-Za-z0-9]){lab}\s*\**\s*[:=]\s*\**\s*({NUM})", text)]
            distinct = sorted(set(hits))
            if not hits:
                flags["missing_item"] = True
            elif len(distinct) > 1:
                flags["numeric_error"] = True
            else:
                if len(hits) > 1:
                    flags["identical_repeat"] = True
                flags["signed_errors"].append(distinct[0] - float(v))
                flags["abs_errors"].append(abs(distinct[0] - float(v)))
                if distinct[0] != float(v):
                    flags["numeric_error"] = True
        if not flags["missing_item"] and not flags["numeric_error"] and not sc["strict_correct"]:
            flags["format_only_error"] = True
        if len(lines) > 4:
            flags["extra_text"] = True
    return flags


def main():
    out = P2A2 / "analysis/if"
    out.mkdir(parents=True, exist_ok=True)
    items = load_items()
    rows = []
    root = P2A / "results/s1"
    for f in sorted(root.glob("*/it*/if/raw.jsonl")):
        model, it = f.parts[-4], int(f.parts[-3][2:])
        for r in {r["key"]: r for r in map(json.loads, open(f))}.values():
            itm = items[r["key"]]
            sc = score(itm, r["response"])
            fl = classify_errors(itm, r["response"], sc)
            rows.append({"model": model, "iteration": it, "item": r["key"], "type": itm["type"],
                         **sc, "truncated": r["truncated"], "generation_tokens": r["generation_tokens"],
                         "numeric_error": fl["numeric_error"], "format_only_error": fl["format_only_error"],
                         "missing_item": fl["missing_item"], "out_of_range": fl["out_of_range"],
                         "extra_text": fl["extra_text"], "identical_repeat": fl["identical_repeat"],
                         "n_signed_errors": len(fl["signed_errors"]),
                         "mean_signed_error": float(np.mean(fl["signed_errors"])) if fl["signed_errors"] else np.nan,
                         "mean_abs_error": float(np.mean(fl["abs_errors"])) if fl["abs_errors"] else np.nan,
                         "mean_pred_abs": np.nan,  # filled for coords below
                         "response": r["response"]})
            # magnitude bias: only successfully parsed coordinates / the single range number
            pred_abs = []
            if itm["type"] in ("coord_copy", "coord_describe"):
                for lab in itm["answer"]:
                    pat = re.compile(rf"(?<![A-Za-z]){lab}\s*\**\s*:\s*\**\s*\(\s*({NUM})\s*,\s*({NUM})\s*\)", re.I)
                    hits = sorted(set((float(a), float(b)) for a, b in pat.findall(r["response"])))
                    if len(hits) == 1:
                        pred_abs += [abs(hits[0][0]), abs(hits[0][1])]
                true_abs = [abs(c) for xy in itm["answer"].values() for c in xy]
                rows[-1]["mean_true_abs"] = float(np.mean(true_abs))
                rows[-1]["mean_pred_abs"] = float(np.mean(pred_abs)) if pred_abs else np.nan
                rows[-1]["abs_ratio_pred_over_true"] = (rows[-1]["mean_pred_abs"] / rows[-1]["mean_true_abs"]
                                                        if pred_abs and rows[-1]["mean_true_abs"] else np.nan)
            elif itm["type"] == "range_number":
                nums = re.findall(NUM, r["response"])
                if len(set(nums)) == 1:
                    pred_abs = [abs(float(nums[0]))]
                mid = abs((itm["answer"]["lo"] + itm["answer"]["hi"]) / 2)
                rows[-1]["mean_true_abs"] = mid
                rows[-1]["mean_pred_abs"] = float(np.mean(pred_abs)) if pred_abs else np.nan
                rows[-1]["abs_ratio_pred_over_true"] = (rows[-1]["mean_pred_abs"] / mid
                                                        if pred_abs and mid else np.nan)
            else:
                rows[-1]["mean_true_abs"] = np.nan
                rows[-1]["mean_pred_abs"] = np.nan
                rows[-1]["abs_ratio_pred_over_true"] = np.nan
            rows[-1]["max_pred_abs"] = float(np.max(pred_abs)) if pred_abs else np.nan
    D = pd.DataFrame(rows)
    D.to_csv(out / "items_detailed.csv", index=False)
    # summaries
    g = D.groupby(["model", "iteration", "type"]).agg(
        n=("item", "size"), relaxed=("relaxed_correct", "mean"), strict=("strict_correct", "mean"),
        format_ok=("format_ok", "mean"), numeric_error=("numeric_error", "mean"),
        format_only=("format_only_error", "mean"), missing=("missing_item", "mean"),
        out_of_range=("out_of_range", "mean"), extra_text=("extra_text", "mean"),
        mean_signed_error=("mean_signed_error", "mean"), mean_abs_error=("mean_abs_error", "mean"),
        mean_pred_abs=("mean_pred_abs", "mean"), mean_abs_ratio=("abs_ratio_pred_over_true", "mean"),
    ).reset_index()
    tot = D.groupby(["model", "iteration"]).agg(
        n=("item", "size"), relaxed=("relaxed_correct", "mean"), strict=("strict_correct", "mean"),
        format_ok=("format_ok", "mean"), numeric_error=("numeric_error", "mean"),
        format_only=("format_only_error", "mean"), missing=("missing_item", "mean"),
        out_of_range=("out_of_range", "mean"), extra_text=("extra_text", "mean"),
        mean_signed_error=("mean_signed_error", "mean"), mean_abs_error=("mean_abs_error", "mean"),
        mean_pred_abs=("mean_pred_abs", "mean"), mean_abs_ratio=("abs_ratio_pred_over_true", "mean"),
    ).reset_index()
    tot["type"] = "all"
    S = pd.concat([g, tot], ignore_index=True)
    S.to_csv(out / "summary_by_type.csv", index=False)
    # descriptive association with WAT JoySad_y (exploratory)
    wat = pd.read_csv(P2A / "analysis/s1/wat/metrics.csv")
    w = wat[(wat.criterion == "relaxed") & (wat.dataset == "all_valid")][["model", "iteration", "JoySad_y_mean",
                                                                           "n"]].rename(columns={"n": "n_wat"})
    ifs = tot.rename(columns={"relaxed": "if_relaxed"})
    m = ifs.merge(w, on=["model", "iteration"], how="inner")
    m.to_csv(out / "if_vs_wat_descriptive.csv", index=False)
    print(S[S.type == "all"][["model", "iteration", "relaxed", "strict", "numeric_error", "format_only",
                              "missing", "mean_abs_ratio"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
