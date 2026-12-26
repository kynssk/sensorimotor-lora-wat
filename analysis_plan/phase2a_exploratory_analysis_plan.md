# Phase 2A analysis plan (fixed before any fine-tuned evaluation output existed)

Written 2026-12-14 (UTC+9) after the smoke test and while the baseline evaluation was running; no trained Phase 2A
adapter had been evaluated. Settings in `configs/phase2a.yaml` and the instruction-following items
(`prompts/if_task/items.jsonl`, scoring in `scripts/if_task.py`) were fixed before training started.

## Rating tasks

- Parsing: `scripts/common.py::parse_rating_response` (pilot), scale 0–5. A dimension is valid if its name occurs
  exactly once with a number in [0, 5]. No repair.
- Format: `strict_format` (exactly the instructed lines in order, nothing else); `all_dims_valid` (all dimensions
  valid, not truncated); two-decimal compliance (every value string has exactly two decimals).
- Targets: SM prompts → Lancaster means (unrounded); Control A/B prompts → Train-fitted scaled values (2 decimals).
  Shuffled conditions are scored against the *true* Lancaster ratings on Valid/Test. On the Train-word recall probe,
  SM-prompt outputs are additionally scored against the *assigned* (deranged) vectors.
- Metrics per dimension: n valid, MAE, RMSE, Pearson r, Spearman ρ, mean/SD of predictions, zero-output rate.
  Correlations are undefined (NaN) if predictions or targets are constant; such dimensions are counted and
  excluded from the mean of per-dimension correlations.
- Aggregates: MAE / RMSE over all valid cells; mean per-dimension Pearson / Spearman; mean within-word profile
  Pearson r (items with all dimensions valid, non-constant profiles); the same after subtracting the Train
  dimension means from predictions and targets; constant Train-mean predictor MAE / RMSE on the same cells.
- Cross-task (common 11-d SM prompt): subsets selected 4 (Gustatory, Visual, Head, Torso), unselected 7, all 11.

## WAT

- Criteria: **relaxed (primary)** = every word has one unique in-range coordinate anywhere in the response
  (identical repeats allowed; two different coordinates for a word → invalid; trailing text / truncation tolerated);
  **normal** = pilot parser (`valid_trial`: all words parsed once, in range, not truncated);
  **strict** = normal and exact format with nothing else (`strict_format`). Definitions copied from the pilot
  (`scripts/wat_reanalysis.py`, `scripts/analyze_wat.py`).
- Descriptives per condition × iteration × criterion: validity rate, mean / SD / 95% t-CI of x and y per word,
  coordinate range, mean distance from the origin, pairwise differences (Joy−Sadness y, Joy−Surprise y,
  Surprise−Sadness y, Joy−Sadness x), Surprise strictly between Joy and Sadness on y (and including boundaries).
- Datasets: (a) all valid trials per condition; (b) trials valid in all seven models at that checkpoint
  (baseline + six conditions); (c) trials valid in both members of each pairwise comparison.
- Comparisons (per checkpoint 200 / 500 / 1000 / 1500): primary SM reduced vs Shuffled reduced, vs Control A,
  vs Control B; SM full vs Shuffled full. Auxiliary: SM full vs SM reduced, Shuffled full vs Shuffled reduced,
  Control A vs Control B, each condition vs baseline. Statistics: difference in means with 95% CI (Welch on all
  valid trials; paired t on pairwise-common trials using the same trial ID = same prompt order and sampling seed)
  and a trial-level bootstrap CI (10,000 resamples). These describe one trained model's sampling distribution;
  they are not inference about training-run reproducibility (single training seed).

## Instruction-following task

- Primary: relaxed correctness rate per item type and overall; secondary: strict correctness and format rate.

## Training

- Train loss (10-iteration windows), validation loss at 0/100/…/500/750/1000/1250/1500, timing, memory.
- Validation-based checkpoint choice (lowest validation loss / best Valid MAE) is auxiliary only; Test and WAT are
  never used for any choice.
