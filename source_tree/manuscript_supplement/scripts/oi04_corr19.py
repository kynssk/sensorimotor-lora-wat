"""OI-04: Pearson correlation matrix of the 19 rated indicators on the final Train set (2,000 words).

Indicators: 11 Lancaster sensorimotor dimensions, 4 Control A and 4 Control B indicators.
  - transformed (primary): the values used as training targets. Lancaster = original means formatted with
    two decimals exactly as in the training answers (f"{v:.2f}", phase2a/scripts/prepare_data.py L326-332);
    Control A/B = Train-fitted log1p/winsorize/min-max/2-decimal values (`AoA` ... `NMorph` columns) of
    phase2a/data/splits/train.csv (identical to phase2b/data/splits/train.csv).
    Note: the `*_r2` columns of train.csv use np.round and differ from f"{v:.2f}" in 5 half-way cells.
  - raw: the untransformed source values (Lancaster means; raw Control A/B columns).
The transformed values are checked against the assistant answers of the s1 training JSONL files.
Descriptive statistics only (no significance tests).
Outputs: manuscript_supplement/analysis/oi04_corr19/ and Supplementary figure figS02 (heatmap).
"""

import json

from supp_style import (DIM_LABEL, P2A, SM11, SM4, SUPP, apply_style, rel, save_figure)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = SUPP / "analysis" / "oi04_corr19"
TRAIN = P2A / "data/splits/train.csv"
CA = ["AoA", "Prevalence", "LDT_RT", "LDT_ACC"]
CB = ["Zipf", "NLett", "PhonN", "NMorph"]
RAW = {"AoA": "aoa_kuperman", "Prevalence": "prevalence_brys", "LDT_RT": "ldt_rt_elp", "LDT_ACC": "ldt_acc_elp",
       "Zipf": "zipf_subtlex", "NLett": "nlett", "PhonN": "phon_n", "NMorph": "nmorph"}
NAMES = SM11 + CA + CB
GROUP_OF = {**{d: "Lancaster sensory" for d in SM11[:6]}, **{d: "Lancaster action" for d in SM11[6:]},
            **{d: "Control A" for d in CA}, **{d: "Control B" for d in CB}}


def frames(train):
    tr = pd.DataFrame({d: train[d].astype(float).map(lambda v: float(f"{v:.2f}")) for d in SM11})
    for c in CA + CB:
        tr[c] = train[c].astype(float)
    raw = pd.DataFrame({d: train[d].astype(float) for d in SM11})
    for c in CA + CB:
        raw[c] = train[RAW[c]].astype(float)
    return tr[NAMES], raw[NAMES]


def jsonl_check(train, tr):
    rows = []
    word_index = {w: i for i, w in enumerate(train.word)}
    for cond, dims in (("sm_full", SM11), ("control_a", CA), ("control_b", CB)):
        n_cells = n_match = 0
        max_diff = 0.0
        with open(P2A / f"data/lora/s1/{cond}/train.jsonl", encoding="utf-8") as f:
            words_seen = set()
            for line in f:
                m = json.loads(line)["messages"]
                user, ans = m[0]["content"], m[1]["content"]
                word = user.split("Word\n\n", 1)[1].split("\n", 1)[0].strip()
                i = word_index[word]
                words_seen.add(word)
                vals = dict(l.split(": ") for l in ans.strip().splitlines())
                for d in dims:
                    diff = abs(float(vals[d]) - tr.iloc[i][d])
                    n_cells += 1
                    n_match += diff < 1e-9
                    max_diff = max(max_diff, diff)
        rows.append({"condition": cond, "n_words_in_jsonl": len(words_seen), "n_cells": n_cells,
                     "n_match": int(n_match), "max_abs_diff": max_diff})
    return pd.DataFrame(rows)


def heatmap(r, title_note, fname):
    apply_style(11)
    n = len(NAMES)
    fig, ax = plt.subplots(figsize=(7.4, 7.0))
    mask = np.triu(np.ones((n, n), bool), k=0)
    show = np.where(mask, np.nan, r.to_numpy())
    im = ax.imshow(show, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="none")
    for i in range(n):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, facecolor="#D9D9D9", edgecolor="none"))
        for j in range(i):
            v = r.iloc[i, j]
            ax.text(j, i, f"{v:.2f}".replace("0.", ".").replace("-", "\u2212"),
                    ha="center", va="center", fontsize=5.6, color="white" if abs(v) > 0.6 else "#222222")
    labels = [DIM_LABEL.get(d, d) + (" *" if d in SM4 else "") for d in NAMES]
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=8.5)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels, fontsize=8.5)
    for b in (5.5, 10.5, 14.5):
        ax.plot([-0.5, b], [b, b], color="#222222", lw=1.0)
        ax.plot([b, b], [b, n - 0.5], color="#222222", lw=1.0)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)
    for (a, b, name) in ((0, 5, "Lancaster sensory"), (6, 10, "Lancaster action"),
                         (11, 14, "Control A"), (15, 18, "Control B")):
        ax.text(b + 0.9, (a + b) / 2, name, va="center", ha="left", fontsize=9.5, fontweight="bold",
                clip_on=False)
    cax = ax.inset_axes([0.60, 0.93, 0.36, 0.028])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-1, -0.5, 0, 0.5, 1])
    cb.set_label("Pearson r", fontsize=9.5)
    cb.ax.tick_params(labelsize=8.5)
    ax.set_title(title_note, fontsize=10.5, pad=8)
    save_figure(fig, fname)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(TRAIN, keep_default_na=False, na_values=[""])
    assert len(train) == 2000 and train.word.is_unique
    tr, raw = frames(train)
    miss = pd.DataFrame({"indicator": NAMES, "group": [GROUP_OF[d] for d in NAMES],
                         "n_missing_transformed": tr.isna().sum().to_numpy(),
                         "n_missing_raw": raw.isna().sum().to_numpy(),
                         "n_unique_transformed": tr.nunique().to_numpy(),
                         "mean_transformed": tr.mean().to_numpy(), "sd_transformed": tr.std(ddof=1).to_numpy(),
                         "mean_raw": raw.mean().to_numpy(), "sd_raw": raw.std(ddof=1).to_numpy()})
    assert not miss[["n_missing_transformed", "n_missing_raw"]].to_numpy().any()
    r_tr, r_raw = tr.corr(method="pearson"), raw.corr(method="pearson")
    chk = jsonl_check(train, tr)
    assert (chk.n_cells == chk.n_match).all() and (chk.n_words_in_jsonl == 2000).all()
    r2 = pd.DataFrame({d: train[f"{d}_r2"].astype(float) for d in SM11})
    diff_cells = [(w, d, tr.loc[i, d], r2.loc[i, d]) for d in SM11 for i, w in enumerate(train.word)
                  if abs(tr.loc[i, d] - r2.loc[i, d]) > 1e-9]
    pd.DataFrame(diff_cells, columns=["word", "dimension", "training_target_f2", "train_csv_r2_column"]).to_csv(
        OUT / "corr19_lancaster_rounding_differences.csv", index=False)
    r2_corr_maxdiff = float((pd.concat([r2, tr[CA + CB]], axis=1)[NAMES].corr() - tr.corr()).abs().to_numpy().max())

    r_tr.to_csv(OUT / "corr19_pearson_transformed_train2000.csv", float_format="%.6f")
    r_raw.to_csv(OUT / "corr19_pearson_raw_train2000.csv", float_format="%.6f")
    (r_tr - r_raw).to_csv(OUT / "corr19_difference_transformed_minus_raw.csv", float_format="%.6f")
    miss.to_csv(OUT / "corr19_descriptives_missing.csv", index=False, float_format="%.6f")
    chk.to_csv(OUT / "corr19_training_target_check.csv", index=False)
    long = []
    for kind, r in (("transformed", r_tr), ("raw", r_raw)):
        for i, a in enumerate(NAMES):
            for b in NAMES[:i]:
                long.append({"version": kind, "indicator_1": a, "indicator_2": b, "group_1": GROUP_OF[a],
                             "group_2": GROUP_OF[b], "r": r.loc[a, b], "n_words": len(train)})
    long = pd.DataFrame(long)
    long.to_csv(OUT / "corr19_pairs_long.csv", index=False, float_format="%.6f")

    off = long[long.version == "transformed"]
    summ = (off.assign(abs_r=off.r.abs()).groupby(["group_1", "group_2"]).abs_r
            .agg(["count", "mean", "max"]).reset_index())
    summ.to_csv(OUT / "corr19_block_summary_transformed.csv", index=False, float_format="%.4f")
    heatmap(r_tr, "Final training set (2,000 words), values used as training targets", "figS02_corr19_heatmap")
    heatmap(r_raw, "Final training set (2,000 words), untransformed source values", "figE_corr19_heatmap_raw")
    meta = {"source": rel(TRAIN), "n_words": len(train), "missing": 0, "method": "Pearson, pairwise complete (no missing values)",
            "transformed_definition": "Lancaster original means formatted f'{v:.2f}' as in the training answers; Control A/B scaled 0-5 values",
            "raw_definition": "Lancaster original means; Control A/B raw source columns", "tests": "none",
            "training_target_check": chk.to_dict(orient="records"),
            "n_cells_f2_vs_r2_column_differ": len(diff_cells),
            "max_abs_corr_difference_if_r2_column_used": r2_corr_maxdiff}
    (OUT / "corr19_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(chk.to_string(index=False))
    print("max |r| transformed off-diagonal:", off.r.abs().max(), off.loc[off.r.abs().idxmax(), ["indicator_1", "indicator_2", "r"]].to_dict())
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
