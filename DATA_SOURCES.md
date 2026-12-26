# Data and model sources

Package: version 1.0.0, release date 2026-12-26.  
DOI: https://doi.org/10.5281/zenodo.25646720  
Repository: https://github.com/kynssk/sensorimotor-lora-wat

Retrieval records below come from the study archive. Licence statements were rechecked on 2026-12-26 against the local licence files and the public distribution pages. Public access and redistribution permission are recorded separately. A processed file is not assumed to be redistributable merely because it is no longer the original download.

## Lancaster Sensorimotor Norms

- Citation: Lynott, Connell, Brysbaert, Brand, and Carney (2020), *Behavior Research Methods*, 52, 1271–1291. https://doi.org/10.3758/s13428-019-01316-z
- Distribution: https://osf.io/7emr6/
- Local retrieval record: 2026-11-30, SHA-256 recorded in the private archive
- Public access: yes
- Redistribution: OSF project licence confirmed as CC BY 4.0
- In this package: split word lists and sensorimotor gold ratings, shuffled sensorimotor targets, and sensorimotor training JSONL, with attribution. The original aggregate CSV is not included.
- Processed-data note: exclusion, splitting, two-decimal rounding, and shuffled reassignment are study modifications of CC BY material and remain subject to CC BY attribution.

## Kuperman age-of-acquisition ratings

- Citation: Kuperman, Stadthagen-Gonzalez, and Brysbaert (2012), *Behavior Research Methods*, 44, 978–990. https://doi.org/10.3758/s13428-012-0210-4
- Distribution used by the study: https://osf.io/d7x6q/ file `AoA_ratings_Kuperman_et_al_BRM_with_PoS.xlsx`
- Public access: yes, the OSF project is public
- Redistribution: OSF node licence field was empty on 2026-12-26. No separate redistribution licence was found.
- In this package: not included. Word-level AoA values and Control A training targets derived from them are withheld.
- Status: hold. Fetch the source from the distributor if a later analysis needs the values.

## Brysbaert word prevalence

- Citation: Brysbaert, Mandera, McCormick, and Keuleers (2019), *Behavior Research Methods*, 51, 467–479. https://doi.org/10.3758/s13428-018-1077-9
- Distribution: https://osf.io/g4xrt/ file `English_Word_Prevalences.xlsx`
- Public access: yes
- Redistribution: OSF licence field is “Other” and points to `license.txt`. That file, downloaded on 2026-12-26, states CC BY-NC-SA 4.0.
- In this package: word-level values are not included. The researcher decided that the first public release will not redistribute word-level prevalence values.
- Status: word-level values withheld from this release. Study aggregates used in supplementary tables are retained. Redistribution terms for those aggregates are not asserted beyond the source statements above.

## SUBTLEX-US

- Citations: Brysbaert and New (2009); Brysbaert, New, and Keuleers (2012); van Heuven, Mandera, Keuleers, and Brysbaert (2014)
- Distribution used by the study: https://osf.io/djpqz/
- Public access: yes
- Redistribution: local `license.txt` and the OSF `license.txt` both state CC BY-NC-SA 4.0
- In this package: word-level values are not included. The researcher decided that the first public release will not redistribute word-level SUBTLEX-US values.
- Status: word-level values withheld from this release. Study aggregates used in supplementary tables are retained. Redistribution terms for those aggregates are not asserted beyond the source statements above.

## SCOPE

- Citation: Gao, Shinkareva, and Desai (2022), *Behavior Research Methods*. https://doi.org/10.3758/s13428-022-01934-0
- Distribution: https://go.sc.edu/scope
- Public access: the project page states that the metabase can be explored and downloaded
- Redistribution: no standalone redistribution licence was found. The project asks users to cite SCOPE and the original source of each variable.
- In this package: SCOPE extracts are not included.
- Status: hold.

## English Lexicon Project

- Citation: Balota et al. (2007), *Behavior Research Methods*, 39, 445–459. https://doi.org/10.3758/BF03193014
- Study access path: ELP variables were taken from a SCOPE export. A direct bulk dump from elexicon.wustl.edu was not used.
- Public access: the ELP site is a research resource; the about page did not return a usable licence page during this audit
- Redistribution: no ELP redistribution licence covering the SCOPE extract was confirmed. A third-party GitHub mirror is not treated as the licence of the study’s source.
- Variables affected: lexical-decision RT and accuracy, phonological neighbourhood, and number of morphemes
- In this package: word-level ELP values are not included.
- Status: hold.

## Glasgow Norms

- Citation: Scott, Keitel, Becirspahic, Yao, and Sereno (2019), *Behavior Research Methods*, 51, 1258–1270. https://doi.org/10.3758/s13428-018-1099-3
- Study use: Phase 1A screening of familiarity as a Control A candidate. Familiarity was not a final Control A or Control B training target.
- Study access path included an OSF file, a Springer supplement, and a JASP data-library copy. The JASP copy is a mirror, not a licence record.
- Public access: the article and supplement pages are publicly reachable
- Redistribution: the Phase 1A study note recorded CC BY 4.0 from the open-access article. This release audit did not reconfirm a separate data licence on the distribution pages. Article open access is not treated here as a confirmed redistribution licence for the norms file.
- In this package: Glasgow source files and word-level familiarity values are not included.
- Status: hold.

## Letter length

- Control B used letter length. In the study tables, the raw `nlett` field equals the character length of the word string.
- Because the word lists are included, raw letter length can be recomputed from those strings. The restored `nlett` scaling parameters also recover the 0–5 letter-length targets.
- This candidate still withholds the Control B target columns and Control B training JSONL, because those files mix letter length with Zipf, phonological neighbourhood, and morpheme counts.

## Gemma 3 and the MLX 4-bit conversion

- Base model used: `mlx-community/gemma-3-4b-it-4bit`
- Revision: `93724907d4ed1745d2fe50baadf3b0b01a65abf2`
- Upstream: Gemma 3, Google
- Hugging Face card for the pinned revision: `license: gemma`
- Terms checked on 2026-12-26: https://ai.google.dev/gemma/terms and https://gemma.ai/resources/terms. The terms page lists Gemma 3 and states that it was last modified on April 1, 2026.
- Prohibited Use Policy checked on 2026-12-26: https://gemma.ai/resources/prohibited_use_policy
- Public access: the model page is publicly visible; the card states that use requires acknowledging the Gemma licence
- Redistribution of weights: governed by the Gemma Terms of Use. Weights are not included here.
- Generation outputs: included. The official terms state that Outputs are not Model Derivatives and that Google claims no rights in Outputs. See `LICENSES/Gemma_terms_notice.md`.

## LoRA adapters

- Adapters are study-trained modifications of the Gemma model.
- Weight files are absent from the analysis archive used for this candidate, and they are excluded from the candidate in any case.
- Redistribution of adapter weights would require a separate check against the Gemma Terms of Use, including notice and use restrictions.
- Structural facts about the adapters are taken from the existing adapter audit, not from weight files in this package.
- Status: weights withheld. Redistribution not decided.

## Third-party code

- Analysis and training code in this package is study-authored, except where a file imports public libraries listed in `environment/requirements-freeze.txt`.
- Those libraries are not vendored.
- The pilot exploratory ANOVA used the R package `anovakun` 1.1.0, whose CRAN record lists MIT + file LICENSE. The R library is not included.
- MLX and MLX-LM were used for training and inference and are not vendored.
