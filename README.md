# Does Learning Sensorimotor-Related Information Alter Spatial–Emotion Mappings in a Large Language Model?

Version 1.0.0 GitHub package. Release date: 2026-12-27.

Author: Kyoshiro Sasaki  
Affiliation: Faculty of Informatics, Kansai University, Japan

- GitHub repository: https://github.com/kynssk/sensorimotor-lora-wat
- Zenodo DOI: 10.5281/zenodo.25646720
- DOI URL: https://doi.org/10.5281/zenodo.25646720

Funding: JSPS KAKENHI Grant Numbers JP26H01243 and JP26K22236.

The code, experimental materials, settings, and documentation are in this GitHub repository. The complete reproducibility package, including saved model generations, analysis tables, figures, and Lancaster-derived ratings, is archived at the Zenodo DOI above.

## What this GitHub package contains

- Study-authored training, evaluation, analysis, and figure code
- Experimental materials, prompts, and the instruction-following item bank
- Configuration files, analysis plans, and environment records
- Licence, citation, data-source, and reproducibility documents
- Adapter configuration and training metadata, without adapter weight files

This GitHub package does not contain the saved model generations, processed analysis tables, manuscript figures, Lancaster-derived gold ratings, or training JSONL. Those files are in the complete package archived on Zenodo.

## What neither package contains

- Base-model weights
- LoRA adapter weights
- Third-party source files (Lancaster original download, Kuperman AoA, Brysbaert prevalence, SUBTLEX-US, SCOPE, ELP)
- Word-level Control A and Control B indicator values
- Control-condition training JSONL
- Virtual environments, caches, credentials, the original Git history, and the unpublished manuscript

## Licence status

No single licence applies to the whole study package. See `LICENSE.md` and `LICENSES/LICENSE_MAP.md`.

- Study-authored code is mapped to the MIT License.
- Study-authored materials, analysis results, tables, and figures are mapped to CC BY 4.0.
- Lancaster-derived ratings remain under CC BY 4.0 and require the Lancaster attribution.
- Model generation outputs are included in the complete package without a blanket licence.
- Third-party source files and word-level control values are not included.

Copyright holder for study-authored code, materials, and results: Kyoshiro Sasaki. This does not include third-party materials.

## Four different reproduction claims

These are not the same. See `REPRODUCIBILITY.md`.

1. **Saved-output analysis and figures.** Requires the complete Zenodo package, including saved generations. The GitHub package alone does not contain those outputs.
2. **Training-data reconstruction.** After obtaining the third-party norms from the official distributors, rebuild exclusions, splits, scaling, shuffled targets, and training JSONL with the included code.
3. **Full training and evaluation rerun.** After obtaining the base model and the third-party norms, train and evaluate again.
4. **Use of trained adapters.** The first release does not include base-model weights or LoRA adapter weights.

## Citation

See `CITATION.cff`.

Sasaki, Kyoshiro. Does Learning Sensorimotor-Related Information Alter Spatial–Emotion Mappings in a Large Language Model? Faculty of Informatics, Kansai University, Japan. Version 1.0.0. 2026-12-27. https://doi.org/10.5281/zenodo.25646720. https://github.com/kynssk/sensorimotor-lora-wat.
