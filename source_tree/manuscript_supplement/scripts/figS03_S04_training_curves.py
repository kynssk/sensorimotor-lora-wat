"""Supplementary Fig. S3 (training / validation loss) and Fig. S4 (Valid rating learning curves).

S3A: training loss reported by MLX every 10 iterations; S3B: validation loss (iterations 0, 100, 200, 300, 400, 500, 750, 1000, 1250, 1500).
    s1: phase2a/analysis/s1/training/losses.csv; s2-s5: phase2b/adapters/<seed>/<condition>/metrics.jsonl.
    Resume duplicates (s3 control_b, iterations 660/670) carry identical values and are kept once.
    Validation loss of the shuffled conditions is computed on valid.jsonl with true (unshuffled) answers.
S4A/B: Valid own-task mean per-dimension Pearson r and MAE (true targets) at iterations 100-1500;
    Baseline (iteration 0, shared) from phase2a/analysis/s1/rating/metrics_summary.csv; dashed grey line in S4B =
    constant (Train-mean) predictor MAE saved in the same table.
All 5 seeds are drawn (s1 exploratory: open markers, dashed); mean and SD use s2-s5 only.
"""

import json

from supp_style import (ALL_SEEDS, CONDITIONS, DATA_DIR, OWN_PROMPT, P2A, P2B, SEEDS, apply_style, curve_grid,
                        rel, save_figure)

import pandas as pd

S1_LOSS = P2A / "analysis/s1/training/losses.csv"
METRICS = {s: P2A / "analysis/s1/rating/metrics_summary.csv" if s == "s1" else
           P2B / f"analysis/{s}/rating/metrics_summary.csv" for s in ALL_SEEDS}
RATING_IT = [100, 200, 300, 400, 500, 1000, 1500]


def load_losses():
    rows, dups = [], []
    s1 = pd.read_csv(S1_LOSS)
    for _, r in s1.iterrows():
        v = r.train_loss if r.kind == "train" else r.val_loss
        rows.append(dict(seed="s1", condition=r.condition, kind=r.kind, iteration=int(r.iteration), value=float(v),
                         source=rel(S1_LOSS)))
    for s in SEEDS:
        for c in CONDITIONS:
            p = P2B / f"adapters/{s}/{c}/metrics.jsonl"
            d = pd.DataFrame([json.loads(l) for l in open(p)])
            d["value"] = d.apply(lambda r: r.train_loss if r.kind == "train" else r.val_loss, axis=1)
            g = d.groupby(["kind", "iteration"]).value
            bad = g.nunique()[g.nunique() > 1]
            assert bad.empty, (s, c, bad)
            for (k, it), n in g.size()[g.size() > 1].items():
                dups.append(dict(seed=s, condition=c, kind=k, iteration=it, n_rows=n, identical=True))
            d = d.drop_duplicates(["kind", "iteration"])
            for _, r in d.iterrows():
                rows.append(dict(seed=s, condition=c, kind=r.kind, iteration=int(r.iteration), value=float(r.value),
                                 source=rel(p)))
    df = pd.DataFrame(rows)
    n = df.groupby(["seed", "condition", "kind"]).size().unstack()
    assert (n["train"] == 150).all() and (n["val"] == 10).all() and len(n) == 30
    its = sorted(df[df.kind == "val"].iteration.unique())
    assert its == [0, 100, 200, 300, 400, 500, 750, 1000, 1250, 1500], its
    return df, pd.DataFrame(dups), n.reset_index()


def load_rating():
    rows, base, const = [], {}, {}
    for s in ALL_SEEDS:
        m = pd.read_csv(METRICS[s])
        m = m[(m["items"] == "valid") & (m.subset == "own") & (m.target == "true")]
        for c in CONDITIONS:
            part = m[(m.model == c) & (m.prompt == OWN_PROMPT[c])]
            assert sorted(part.iteration) == RATING_IT, (s, c, sorted(part.iteration))
            for _, r in part.iterrows():
                for q in ("mean_dim_pearson", "mae"):
                    rows.append(dict(seed=s, condition=c, iteration=int(r.iteration), quantity=q, value=float(r[q]),
                                     n_dims_corr_undefined=int(r.n_dims_corr_undefined), source=rel(METRICS[s])))
                const.setdefault(c, set()).add(round(float(r.const_mae), 12))
    m = pd.read_csv(METRICS["s1"])
    b = m[(m.model == "baseline") & (m["items"] == "valid") & (m.subset == "own") & (m.target == "true")]
    for c in CONDITIONS:
        r = b[b.prompt == OWN_PROMPT[c]]
        assert len(r) == 1
        base[c] = {"mean_dim_pearson": float(r.mean_dim_pearson.iloc[0]), "mae": float(r.mae.iloc[0])}
    assert all(len(v) == 1 for v in const.values())
    return pd.DataFrame(rows), base, {c: next(iter(v)) for c, v in const.items()}


def main():
    apply_style(12)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    loss, dups, counts = load_losses()
    loss.to_csv(DATA_DIR / "figS03_losses_long.csv", index=False, float_format="%.6f")
    dups.to_csv(DATA_DIR / "figS03_resume_duplicates.csv", index=False)
    counts.to_csv(DATA_DIR / "figS03_point_counts.csv", index=False)
    for kind, name, lab, xt in (("train", "figS03a_training_loss", "Training loss", [0, 500, 1000, 1500]),
                                ("val", "figS03b_validation_loss", "Validation loss",
                                 [100, 500, 1000, 1500])):
        v = loss[loss.kind == kind]
        notes = None
        if kind == "val":
            v0 = v[v.iteration == 0]
            assert (v0.groupby("condition").value.nunique() == 1).all()
            notes = {c: f"iteration 0: {v0[v0.condition == c].value.iloc[0]:.2f}" for c in CONDITIONS}
            v = v[v.iteration > 0]
        fig, summ = curve_grid(v, lab, xt, (-30, 1530) if kind == "train" else (40, 1560),
                               markers=(kind == "val"), notes=notes)
        summ.to_csv(DATA_DIR / f"{name}_summary_s2_s5.csv", index=False, float_format="%.6f")
        save_figure(fig, name)

    rating, base, const = load_rating()
    pd.DataFrame([dict(condition=c, prompt=OWN_PROMPT[c], baseline_mean_dim_pearson=base[c]["mean_dim_pearson"],
                       baseline_mae=base[c]["mae"], constant_predictor_mae=const[c], source=rel(METRICS["s1"]))
                  for c in CONDITIONS]).to_csv(DATA_DIR / "figS04_baseline_reference.csv", index=False,
                                                float_format="%.6f")
    rating.to_csv(DATA_DIR / "figS04_valid_rating_long.csv", index=False, float_format="%.6f")
    xt = [100, 300, 500, 1000, 1500]
    for q, name, lab, ref in (("mean_dim_pearson", "figS04a_valid_pearson", "Mean per-dimension\nPearson r", None),
                              ("mae", "figS04b_valid_mae", "MAE (0–5 scale)", const)):
        v = rating[rating.quantity == q]
        fig, summ = curve_grid(v, lab, xt, (40, 1560), baseline={c: base[c][q] for c in CONDITIONS},
                               ref=ref, ref_label="Constant (Train mean) predictor")
        summ.to_csv(DATA_DIR / f"{name}_summary_s2_s5.csv", index=False, float_format="%.6f")
        save_figure(fig, name)
    last = rating[(rating.iteration == 1500) & rating.seed.isin(SEEDS)].groupby(["quantity", "condition"]).value
    print(last.agg(["mean", "std"]).round(3))
    print("loss duplicates:", dups.to_dict(orient="records"))
    print(counts.groupby("seed")[["train", "val"]].agg(["min", "max"]))


if __name__ == "__main__":
    main()
