# Change history

## public_candidate

Initial review package. Study-authored files were left unlicensed pending researcher approval. Aggregate control statistics were retained, while `scaling_params.json` was withheld.

## public_final_candidate

Preserved copy of the first finalisation:

- Split licence map added, with author fields still as placeholders
- One email-like model generation masked
- Public rating analyser updated so saved control aggregates survive a saved-output rebuild

## public_release_candidate

Pre-publication adjustment of `public_final_candidate`. The earlier directories were not modified.

- Author, affiliation, copyright holder, and manuscript title filled in from the researcher’s instructions
- DOI, repository URL, and public release date remained placeholders
- Aggregate scaling parameters and scaling summaries restored, following the decision to retain study aggregates
- Reconstruction check recorded: included predictions, aggregate errors, and scaling parameters do not recover withheld word-level control gold values, except letter length, which is determined by the included word strings
- Gemma Terms of Use and Prohibited Use Policy rechecked against the official pages on 2026-12-26
- README and reproducibility notes distinguish saved-output reproduction, training-data reconstruction, full rerun, and adapter use

## Version 1.0.0 release preparation

Prepared from `public_release_candidate` without changing that candidate.

- Version set to 1.0.0
- Zenodo DOI recorded as 10.5281/zenodo.25646720
- GitHub repository recorded as https://github.com/kynssk/sensorimotor-lora-wat
- Licence scope, third-party exclusions, and the approved generation masking are unchanged
- The GitHub tree is the code and documentation subset; the complete package is archived on Zenodo

## Version 1.0.0 release metadata

- Release date set to 2026-12-26 in the pre-publication package; the public release date is 2026-12-27
- Funding recorded: JSPS KAKENHI Grant Numbers JP26H01243 and JP26K22236
- README, citation, licence notices, and reproducibility notes use the release DOI, repository URL, and date
