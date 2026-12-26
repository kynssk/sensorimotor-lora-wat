# Supplementary figure and table captions (English drafts, provisional numbering)

Numbers are provisional and will be reassigned once the order of citation in the main text is fixed. Conventions used throughout: s1 = exploratory seed (Phase 2A); s2–s5 = confirmatory seeds (Phase 2B). Unless stated otherwise, means and SDs are computed over s2–s5 only; when s1 is shown it is overlaid with open black markers and is not included in these statistics. "Baseline" is the shared non-fine-tuned model (iteration 0). Descriptive figures carry no significance markers.

## Supplementary body

**Figure S1. Selection of the four sensorimotor dimensions for the reduced condition.** (A) Mean five-fold cross-validated R² for predicting the seven unselected Lancaster dimensions from four selected dimensions, for all 150 combinations of two perceptual and two action dimensions, ranked (final training set, Phase 1B.2 design). The selected combination (Gustatory, Visual, Head, Torso) ranked first (mean CV R² = .367). The dashed line shows the best of all 330 unconstrained four-dimension combinations (.373). (B) The ten best combinations, with the proportion of 20 resamples (80% of the training words) in which each ranked first and their mean rank (range) across resamples.

**Figure S2. Correlations among the 19 rating targets in the final training set (n = 2,000 words).** Pearson correlations between the 11 Lancaster sensorimotor dimensions and the four Control A and four Control B measures, computed on the values used as training targets: Lancaster means with two decimals, and control measures after the training-set transformation to the 0–5 scale (Supplementary Section S3). There were no missing values. Asterisks mark the four dimensions of the reduced sensorimotor condition. No significance tests were performed. The matrix of untransformed values is given in Figure E1.

**Figure S3. Training and validation loss.** (A) Training loss reported every 10 iterations. (B) Validation loss on the 200 validation words at the evaluated checkpoints. The iteration-0 value is identical across seeds and is printed in each panel instead of being plotted. For the shuffled conditions, validation loss is computed against the true (unshuffled) ratings. All five seeds are shown; the mean line and ±1 SD band use s2–s5.

**Figure S4. Rating performance on the validation words across training.** (A) Mean per-dimension Pearson correlation and (B) mean absolute error between predicted and true ratings for each condition's own rating task. Dotted line: Baseline. Dashed grey line in B: error of a constant predictor that always outputs the training mean. All five seeds are shown; the mean and ±1 SD band use s2–s5.

**Figure S5. Per-dimension correlations on the test words after training (iteration 1500).** Pearson correlations between predicted and true ratings for each dimension of each condition's own task. Coloured points: s2–s5. Open points: s1. Black symbols: mean ± SD over s2–s5. Dotted segments: Baseline. In A and B, circles denote the sensorimotor condition and triangles the shuffled condition. "Constant prediction" marks dimensions for which a model produced the same value for every test word in every seed, so the correlation is undefined.

**Figure S6. Vertical positions of the emotion words across training (relaxed criterion).** Mean y coordinate of (A) joy, (B) surprise and (C) sadness, and (D) the joy − surprise y difference, at iterations 200, 500, 1000 and 1500. The joy − sadness difference is shown in main-text Figure 5. Coloured lines: s2–s5. Black line and band: mean ± SD. Dotted line: Baseline. Versions with s1 overlaid are given in the electronic appendix.

**Figure S7. Distances between emotion words after training (iteration 1500, relaxed criterion).** Euclidean distances between joy and sadness, joy and surprise, and surprise and sadness, averaged over valid trials within each seed, and their mean. These values are descriptive; no tests were performed. Points: seeds. Black bars: mean ± SD over s2–s5. Dotted line: Baseline.

**Figure S8. Proportion of valid word-arrangement trials under three validity criteria.** Relaxed (primary), normal (original parser) and strict (exact output format) criteria. This is the approved figure, reproduced unchanged from the main-text figure set; the version with s1 overlaid is in the electronic appendix.

**Figure S9. Planned contrasts recomputed with all five seeds.** (A) Joy − sadness y difference at iteration 1500 (relaxed criterion, all valid trials), with mean ± SD over s1–s5. (B) Seed-level paired differences for the four planned contrasts, with the mean and 95% CI (n = 5); Holm-adjusted p values are over the four contrasts within this seed set. Unlike the other figures, s1 (open markers) is included in the statistics of this figure. This analysis supplements the confirmatory analysis (s2–s5) in main-text Figure 3C.

**Figure S10. Sensitivity of the planned contrasts to the validity criterion and the trial set.** For each contrast, rows give the relaxed, normal and strict criteria, each with all valid trials, trials valid in all conditions, or trials valid in both conditions of the contrast (pairwise). The first row (bold) is the primary analysis. (A) Confirmatory seeds s2–s5 (n = 4). (B) All seeds s1–s5 (n = 5). Diamonds and lines: mean seed-level difference and 95% CI. Holm-adjusted p values are over the four contrasts within each seed set × criterion × trial set. For the pairwise rows, this Holm correction was added at the manuscript stage as a supplementary correction; uncorrected p values are listed in Table S10. †: seeds with fewer than 10 valid trials in the contrast (for example, s4 has only two strict-criterion trials in the SM-reduced condition), so these rows should be interpreted with caution.

**Table S1. Construction of the word pool and the data splits.** Exclusion cascade from the Lancaster norms to the 18,531 common complete words; the leak audit that defined the 13,207 candidate replacement words; and the final split sizes.

**Table S2. The ten best four-dimension combinations (S2+M2).** Mean, minimum and SD of fold-wise CV R², rank, and rank stability across 20 resamples.

**Table S3. Rating targets and their transformation.** For each of the 19 measures: source column, training-target definition, log1p flag, training-set 1st and 99th percentiles, and descriptive statistics on the final training set before and after transformation.

**Table S4. Model, LoRA, training and evaluation settings and random seeds.**

**Table S5. Prompt, answer and loss-target token counts by condition.**

**Table S6. Rating performance on the test words at iteration 1500.** Mean per-dimension Pearson and Spearman correlations, MAE, RMSE, constant-predictor MAE and the number of dimensions with undefined correlations: mean (SD) over s2–s5, each seed, s1 (exploratory) and Baseline.

**Table S7. Per-dimension correlations on the test words at iteration 1500** (values plotted in Figure S5).

**Table S8. Word-arrangement descriptives at iteration 1500 (relaxed criterion).** Mean x and y coordinates of the three emotion words, y differences, pairwise distances, and R_y (threshold 0.01): mean (SD) over s2–s5, s1 and Baseline.

**Table S9. Planned contrasts with the confirmatory seeds (s2–s5, primary) and with all five seeds (s1–s5, supplementary).** n, mean difference, SD, 95% CI, t, df, p, d_z, sign counts and Holm-adjusted p (four contrasts per seed set).

**Table S10. Sensitivity analyses.** Seed set × criterion × trial set × contrast: estimate, 95% CI, t, df, d_z, uncorrected and Holm-adjusted p, and valid trials per seed. Holm p for the pairwise trial set is the supplementary correction added at the manuscript stage.

**Table S11. Valid word-arrangement trials at iteration 1500** (out of 120 per model) by seed, condition and criterion; Baseline at iteration 0.

**Table S12. Instruction-following accuracy by item type at iteration 1500** (relaxed and strict scoring, format compliance; 20 items per type).

## Electronic appendix

**Figure E1.** As Figure S2, computed on untransformed values (Lancaster means; raw control measures).

**Figures E2–E5 (s1-overlay versions).** Figure S6 and Figure S7 with s1 overlaid (`figS06*_with_s1`, `figS07_pair_distances_with_s1`), Figure S8 with s1 overlaid (`figS08_wat_validity_three_criteria_with_s1`), and the approved s1-overlay versions of main-text Figures 2–6 (`manuscript_figures/figure*/figures/*_with_s1.*`). In all of these, s1 is overlaid only; statistics remain s2–s5.

**Figure E6 (existing, design phase).** Distributions of the control measures before and after scaling (`phase1b2/figures/scaling/distribution_comparison.*`).

**Figure E7 (existing, s1 only, exploratory).** xy scatter plots of the three emotion words (`phase2a/figures/s1/wat/xy_scatter_*`).

**Figure E8 (existing).** Decomposition of the change in joy and sadness positions (`phase2b/figures/main/pattern_joy_sadness_it1500.*`; not restyled).

**Table E1.** The 80 instruction-following items (type, prompt, correct answer).

**Table E2.** Valid word-arrangement trials for all seeds, conditions, checkpoints and criteria.

**Data files E3.** Seed-level values behind every supplementary figure (`figure_data/`), the 19-measure correlation matrices (`analysis/oi04_corr19/`) and the pairwise Holm correction (`analysis/oi13_holm_pairwise/`).
