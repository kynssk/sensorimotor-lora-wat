# Data dictionary

Paths are relative to this package. Confirmatory files use seeds `s2`–`s5`. Exploratory files use seed `s1`.

## Word splits

`data/word_splits/{train,valid,test}_words.csv`

| Column | Meaning |
|---|---|
| word | Word form as used in the study, uppercase |
| key | Case-folded match key |
| exclusion_reason | Empty for retained split words |
| origin | Split provenance field from the study table |

Train has 2,000 words. Valid and Test have 200 words each. The same split is used for `s1` and for `s2`–`s5`.

## Sensorimotor gold ratings

`data/gold_ratings/lancaster_{train,valid,test}_sensorimotor.csv`

| Column | Meaning |
|---|---|
| word, key | Join keys |
| Auditory … Torso | Lancaster mean rating used as the sensorimotor target |
| `*_r2` | Two-decimal training target |

These files are separate from model outputs. They are Lancaster-derived and require CC BY 4.0 attribution.

Control indicator columns are intentionally absent.

## Training JSONL

`data/training_jsonl/`

Each line is a chat example with `messages`. Included conditions: `sm_full`, `sm_reduced`, `shuffled_full`, `shuffled_reduced`. Control A and Control B JSONL are omitted because the assistant targets contain withheld third-party values.

Shuffled conditions use a within-block derangement. The mapping tables are in `data/shuffle/`. Assigned sensorimotor values in those tables are Lancaster ratings of the donor word.

## Model outputs

`results/raw/`

| Task directory pattern | Content |
|---|---|
| `rating__*/raw.jsonl` | One line per word. `response` and `values` are model generations. Gold ratings are not stored in these files. |
| `wat/raw.jsonl` | One line per trial. `response` and `coordinates` are model generations. `order` is the planned word order. |
| `if/raw.jsonl` | One line per instruction-following item. `response` is the model generation. `score` is the study scorer output. In this package, one email-like string in one saved response was replaced with `[REDACTED_EMAIL_LIKE_STRING]`. The stored score for that item is unchanged. See `LICENSES/MODEL_OUTPUTS_NOTICE.md`. |

`run_meta.json` records task, condition, iteration, model revision, prompt hash, and adapter hash. Local adapter paths were replaced with `[LOCAL_PATH]`.

## WAT plan and validity

`materials/wat/main_v2_trial_plan.csv`

| Column | Meaning |
|---|---|
| trial | Trial index |
| order | Presentation order code |
| seed | Trial generation seed |

Validity criteria used later:

- relaxed: primary criterion; a trial is usable when each emotion word has one in-range coordinate pair
- normal: original parser, no word issues, not truncated
- strict: exact output format

Coordinates and validity flags derived from saved WAT responses are in `results/processed/experimental/` and in `source_tree/phase2b/analysis/`.

## Instruction following

`materials/instruction_following/items.jsonl` contains the 80 fixed items. Scoring rules are in `materials/instruction_following/SCORING.md`.

## Training traces

`results/processed/training_traces/`

| File | Meaning |
|---|---|
| metrics.jsonl | Training loss and validation loss records |
| train_summary.json | End-of-run training summary |
| adapter_config.json | LoRA configuration without weights |
| run_meta.json | Training provenance |

Adapter weight files are not included.

## Processed analysis tables

`tables/experimental/` and `results/processed/experimental/`

| File | Meaning |
|---|---|
| primary_metrics_it1500.csv | Seed-level Joy − Sadness y difference at iteration 1500 |
| tests_confirmatory_s2_s5.csv | Four planned contrasts and Holm adjustment for `s2`–`s5` |
| tests_all_s1_s5.csv | Supplementary contrasts using all five seeds |
| rating_old_new_sm11_test.csv | Sensorimotor rating correlations for unified and original prompts |
| wat_words.csv | Emotion-word coordinates |
| wat_relative.csv | Surprise relative position |
| wat_learning_curves.csv | Joy − Sadness across checkpoints |
| wat_validity.csv | Valid-trial rates |
| sensitivity_metrics.csv | Sensitivity analyses |

## Scaling parameters

`data/scaling/scaling_params.json` and the matching `source_tree` copies record the Train-fitted transform for the control indicators: optional `log1p`, `q01`, and `q99`. These are aggregate parameters, not word-level source values.

## Withheld fields

The following are not columns in the public split files: AoA, Prevalence, lexical-decision RT and accuracy, Zipf, phonological neighbourhood, and number of morphemes, including their rescaled 0–5 forms.

Included control-task rows keep model predictions and leave the word-level gold cells blank. Saved control metrics keep aggregate quantities such as MAE and `target_mean`. Those aggregates, together with the included predictions and scaling parameters, do not uniquely recover the withheld word-level gold values for AoA, Prevalence, lexical-decision measures, Zipf, phonological neighbourhood, or number of morphemes. No word-level signed residual file is included. Letter length is recoverable from the included word strings, as noted in `DATA_SOURCES.md`.
