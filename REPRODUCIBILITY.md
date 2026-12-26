# Reproducibility

This version 1.0.0 package separates four claims. They are not interchangeable.

The GitHub package contains the code and documentation. Saved-output analysis and figures require the complete package intended for the reserved Zenodo DOI 10.5281/zenodo.25646720. That record is not yet public.

## 1. Saved-output analysis and figures

Starting from the saved model generations in the complete package, recompute the reported analyses and figures without training or new inference.

Work from a copy of the complete package `source_tree/`, not from a private archive.

```bash
python3.12 -m venv /tmp/release_venv
/tmp/release_venv/bin/pip install pandas==3.1.1 numpy==2.5.4 scipy==1.18.1 matplotlib==3.11.2 PyYAML==6.0.3
export MPLCONFIGDIR=/tmp/mpl_release
cd source_tree
python phase2b/scripts/build_analysis.py
python manuscript_figures/figure1_learning_generalization/scripts/make_figure1.py
python manuscript_figures/figure2_transfer_unselected/scripts/make_figure2.py
python manuscript_figures/figure3_spatial_emotion_mapping/scripts/make_figure3.py
python manuscript_figures/figure4_surprise_relative_position/scripts/make_figure4.py
python manuscript_figures/figure5_learning_curves/scripts/make_figure5.py
python manuscript_figures/figure6_instruction_following/scripts/make_figure6.py
```

Sensorimotor rating metrics can be recomputed from saved predictions and the included Lancaster gold ratings.

Control A/B own-task results have two different meanings:

- **Saved aggregate reload.** The package includes previously computed Control A/B aggregate metrics. The release-candidate rating script keeps those saved aggregate rows when word-level control gold is absent. Figures that read those aggregate tables can be regenerated from the saved aggregates.
- **Independent word-level rescoring.** This package cannot recompute Control A/B own-task error from word-level control gold, because those gold values are not included. Model predictions for the control tasks are included, with the `true` cells left blank.

Primary confirmatory settings:

- seeds `s2`–`s5`
- iteration 1500
- WAT validity criterion: relaxed
- trial set: all valid trials
- four planned contrasts, Holm-adjusted within that family

`s1` is exploratory. Supplementary all-seed tables are labelled separately.

A saved-output check is not evidence that a new training run will produce identical generations.

## 2. Training-data reconstruction

This step is not executed in the preparation of this candidate. A third party would:

1. Obtain the Lancaster norms from https://osf.io/7emr6/.
2. If Control A/B training files must be rebuilt, obtain Kuperman AoA, Brysbaert prevalence, SUBTLEX-US, and the ELP variables from their distributors. SCOPE was the study’s access path for the ELP columns.
3. Run the included preprocessing code to rebuild exclusions, splits, scaling, shuffled targets, and training JSONL.

The included scaling parameters document the Train-fitted transform. They do not replace the source norms.

## 3. Full training and evaluation rerun

This step is not executed here. It requires the reconstructed training data, the base model `mlx-community/gemma-3-4b-it-4bit` at revision `93724907d4ed1745d2fe50baadf3b0b01a65abf2`, the included training and evaluation code, and the recorded seeds.

Training seeds:

- `s1` historical streams: presentation order 20261214, LoRA initialisation 20261214, shuffle derangement 20261213
- `s2`–`s5`: master 20261220, stream value `20261220 + 1000*k + stream`, where stream 1 is presentation order, 2 is LoRA initialisation, and 3 is shuffle derangement

## 4. Use of trained adapters

The first release does not include base-model weights or LoRA adapter weights. Using the trained adapters requires those adapter files and the base model. Adapter files are not part of this candidate.

## Environment

The study environment record lists Python 3.12.10, MLX 0.32.4, MLX-LM 0.32.2, pandas 3.1.1, NumPy 2.5.4, SciPy 1.18.1, and Matplotlib 3.11.2. See `environment/`.

Saved-output analysis needs the table and statistics packages. It does not need the GPU stack.

## Analysis plans

The frozen plans are in `analysis_plan/`. They are the study’s original Japanese plan documents. The confirmatory plan fixes the primary metric, the four contrasts, the seed set, and the rule that those choices are not changed after seeing the results.
