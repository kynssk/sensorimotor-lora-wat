# Licence map

This package does not use one licence for every file. Path rules below are relative to the package root. If a file matches more than one rule, the more specific rule wins.

## MIT License

Study-authored code:

- `scripts/**/*.py`
- `scripts/**/*.sh`
- `source_tree/**/*.py`
- `source_tree/**/*.sh`
- `figures/**/scripts/**/*.py`
- `source_tree/phase1a/scripts/download_sources.sh`

See `MIT.txt`. Copyright holder for study-authored code: Kyoshiro Sasaki.

## CC BY 4.0, study-authored

Study-authored materials, plans, configurations, documentation written for this release, analysis tables, and figures, except where a file also contains Lancaster values or model generations:

- `README.md`, `CITATION.cff`, `DATA_SOURCES.md`, `DATA_DICTIONARY.md`, `REPRODUCIBILITY.md`, `CHANGELOG.md`
- `LICENSES/*.md` written for this release
- `analysis_plan/`
- `configs/`
- `environment/`
- `materials/`
- `tables/`
- `figures/` image and table files
- `results/processed/`
- `data/word_splits/` word lists only if they are treated as study split records; the word forms themselves come from the Lancaster norms and also require the Lancaster attribution
- study-authored tables under `source_tree/**/tables/`, `source_tree/**/analysis/`, `source_tree/**/figures/`, and `source_tree/manuscript_*/`

See `CC_BY_4.0_STUDY_NOTICE.md`.

## CC BY 4.0, Lancaster Sensorimotor Norms

Derived from Lynott et al. (2020), OSF project https://osf.io/7emr6/:

- `data/gold_ratings/`
- Lancaster rating columns and two-decimal training targets in split and recall tables
- shuffled sensorimotor assigned ratings
- sensorimotor and shuffled training JSONL assistant targets
- `items_long.csv` column `true` where the dimension is a Lancaster dimension

See `Lancaster_CC_BY_4.0_NOTICE.md`. Modifications: item exclusion, Train/Valid/Test assignment, two-decimal rounding, and shuffled reassignment.

## No blanket licence: model outputs

- `results/raw/**/raw.jsonl`
- `source_tree/**/results/**/raw.jsonl`
- model `response`, `values`, `coordinates`, and `pred` fields
- `source_tree/**/analysis/**/if/items.csv` response text

See `MODEL_OUTPUTS_NOTICE.md`.

## Mixed files

Some files combine differently licensed parts. Examples:

- `items_long.csv`: `pred` is a model output; `true` is a Lancaster rating when the dimension is sensorimotor. Control `true` cells are blank.
- training JSONL: the prompt text is a study material; the assistant target is a Lancaster-derived rating.
- rating `metrics_*.csv`: study analysis results computed from model outputs and Lancaster gold ratings.

Use the rule for each part. Do not relicense the Lancaster part or the model-output part as study-only CC BY material.

## Retained study aggregates derived from third-party control sources

Descriptive statistics, correlations, scaling parameters, and aggregate evaluation metrics are retained by researcher decision. They are not word-level source tables. This map does not treat them as a redistribution of the original third-party files. The underlying source terms remain with the distributors. See `../DATA_SOURCES.md`.

- `data/scaling/`
- matching `scaling_params.json` and `scaling_summary.csv` copies under `source_tree/`

## Not included, original terms remain with the distributor

Kuperman AoA, Brysbaert prevalence, SUBTLEX-US, SCOPE, ELP, Glasgow Norms, Gemma weights, and LoRA adapter weights are not in this package. See `../DATA_SOURCES.md`.

## Third-party libraries

Python and R libraries used by the code are not vendored. Their own licences apply to those libraries.
