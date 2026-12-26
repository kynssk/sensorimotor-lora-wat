# Data sources and licenses (Phase 1A)

Release note (2026-12-26): this file is the study’s historical Phase 1A note. Current redistribution decisions for this package are in the package-level `DATA_SOURCES.md`. Where the two differ, `DATA_SOURCES.md` controls. Word-level third-party control values are not included in this package.

Retrieval date (UTC): 2026-12-11. Checksums: `phase1a/raw/SHA256SUMS`.

## Databases used in analysis

### 1. Lancaster Sensorimotor Norms (existing project data; not re-downloaded)

| Field | Value |
|---|---|
| Full name | The Lancaster Sensorimotor Norms |
| Citation | Lynott, D., Connell, L., Brysbaert, M., Brand, J., & Carney, J. (2020). *Behavior Research Methods, 52*, 1271–1291. |
| DOI | https://doi.org/10.3758/s13428-019-01316-z |
| URL | https://osf.io/7emr6/ |
| N words | 39,707 |
| Indicators | 11 perceptual/action means (0–5) |
| License | CC BY 4.0 |
| Path | `data/raw/lancaster_sensorimotor_norms/` (unchanged) |

### 2. Kuperman et al. (2012) Age of Acquisition

| Field | Value |
|---|---|
| Full name | Age-of-acquisition ratings for 30,000 English words |
| Citation | Kuperman, V., Stadthagen-Gonzalez, H., & Brysbaert, M. (2012). *Behavior Research Methods, 44*, 978–990. |
| DOI | https://doi.org/10.3758/s13428-012-0210-4 |
| URL | https://osf.io/d7x6q/ (file `AoA_ratings_Kuperman_et_al_BRM_with_PoS.xlsx`, OSF id `vb9je`) |
| N words | 31,124 |
| Indicator used | `Rating.Mean` (years; retrospective AoA) |
| Method | Crowdsourced ratings of age (years) at which the word was learned |
| Scale | Continuous years |
| License | Not separately stated on OSF; publicly posted by authors for research use. Cite the paper. Redistribution: follow OSF project terms; keep local copy for reproducibility. |
| Retrieved | 2026-12-11 |
| Path | `phase1a/raw/kuperman_aoa/AoA_ratings_Kuperman_et_al_BRM_with_PoS.xlsx` |

### 3. Brysbaert et al. (2019) Word Prevalence

| Field | Value |
|---|---|
| Full name | Word prevalence norms for 62,000 English lemmas |
| Citation | Brysbaert, M., Mandera, P., McCormick, S. F., & Keuleers, E. (2019). *Behavior Research Methods, 51*, 467–479. |
| DOI | https://doi.org/10.3758/s13428-018-1077-9 |
| URL | https://osf.io/g4xrt/ (file `English_Word_Prevalences.xlsx`, OSF id `nbu9e`) |
| N words | 61,855 (Prevalence sheet) |
| Indicator used | `Prevalence` (probit / z of proportion known) |
| Method | Large online vocabulary test (known vs unknown); probit transform of % known |
| Scale | Approx. −2.576 to +2.576 |
| License | Public OSF deposit for research; cite paper. |
| Retrieved | 2026-12-11 |
| Path | `phase1a/raw/brysbaert_prevalence/English_Word_Prevalences.xlsx` |
| Note | Casefold duplicates for `true`/`false` (Excel boolean-like forms). Documented in report; first row kept after casefold. |

### 4. SUBTLEX-US (frequency & contextual diversity)

| Field | Value |
|---|---|
| Full name | SUBTLEX-US word frequencies with PoS and Zipf |
| Citations | Brysbaert & New (2009) *BRM* 41:977–990; Brysbaert, New & Keuleers (2012) *BRM* 44:991–997; van Heuven et al. (2014) *QJEP* 67:1176–1190 |
| DOI (2009) | https://doi.org/10.3758/BRM.41.4.977 |
| URL | https://osf.io/djpqz/ (file id `7wx25`); also https://www.ugent.be/pp/experimentele-psychologie/en/research/documents/subtlexus |
| N words | 74,286 |
| Indicators used | `Zipf-value`, `Lg10WF`, `Lg10CD`, `SUBTLCD` |
| Method | American English film/TV subtitle corpus (~51M words, 8,388 films) |
| License | **CC BY-NC-SA 4.0** (`phase1a/raw/subtlex_us/license.txt`) — non-commercial research OK; share-alike if adapted |
| Retrieved | 2026-12-11 |
| Path | `phase1a/raw/subtlex_us/SUBTLEX_US_PoS_Zipf.xlsx` |

### 5. Glasgow Norms (familiarity; auxiliary scales)

| Field | Value |
|---|---|
| Full name | The Glasgow Norms: ratings of 5,500 words on nine scales |
| Citation | Scott, G. G., Keitel, A., Becirspahic, M., Yao, B., & Sereno, S. C. (2019). *Behavior Research Methods, 51*, 1258–1270. |
| DOI | https://doi.org/10.3758/s13428-018-1099-3 |
| URLs | Springer ESM CSV; OSF https://osf.io/42s65/ (`GlasgowNorms.xlsx`); JASP data library CSV used for clean headers |
| N words | 5,553 (incl. sense-disambiguated forms) |
| Indicator used (Control A candidate) | Familiarity mean (`M FAM`), 1–7 |
| Excluded from control targets | Valence, arousal, dominance, concreteness, imageability, semantic size (sensorimotor/affect-related) |
| Method | Same participants rate all nine scales; ~33 ratings/word |
| License | CC BY 4.0 (open access article + supplement) |
| Retrieved | 2026-12-11 |
| Paths | `glasgow_norms/Glasgow_Norms.csv` (analysis), `Glasgow_Norms_ESM.csv`, `GlasgowNorms_OSF.xlsx` |

### 6. English Lexicon Project variables (via SCOPE extract)

| Field | Value |
|---|---|
| Full name | English Lexicon Project (ELP) |
| Citation | Balota, D. A., et al. (2007). *Behavior Research Methods, 39*, 445–459. |
| DOI | https://doi.org/10.3758/BF03193014 |
| URL | https://elexicon.wustl.edu/ |
| Indicators used | OLD20, Orth_N, NPhon, NSyll, NMorph, Phon_N, LexicalD_RT_V_ELP, LexicalD_ACC_V_ELP, NLett |
| OLD20 citation | Yarkoni, T., Balota, D., & Yap, M. (2008). *Psychonomic Bulletin & Review, 15*, 971–979. |
| Method | Megastudy lexical decision / naming; lexical characteristics on ~40k words (neighborhood norms also on larger lexicon) |
| License | Data accessed via SCOPE export for research; cite Balota et al. / Yarkoni et al. Direct bulk dump from elexicon was not used (interactive query site). |
| Path | Columns inside `phase1a/raw/scope/scope_lancaster_query.csv` |

### 7. SCOPE (South Carolina Psycholinguistic Metabase)

| Field | Value |
|---|---|
| Full name | SCOPE: The South Carolina Psycholinguistic Metabase |
| Citation | Gao, C., Shinkareva, S. V., & Desai, R. H. (2022). *Behavior Research Methods*. |
| DOI | https://doi.org/10.3758/s13428-022-01934-0 |
| URL | https://go.sc.edu/scope / https://sc.edu/.../scope/search.php |
| Version | Site reports Version 1.3 (August 2025) |
| Role in Phase 1A | (1) Selected-variable CSV export used for ELP columns; (2) full `data_with_metadata.xlsx` download in progress/for archive |
| License | Public research metabase; cite Gao et al. **and** original variable sources |
| Note | An unrelated Zenodo file named `All_scope_data_.xlsx` (record 8086781) is **not** SCOPE; do not use it. |

## Databases considered but not fully mirrored locally

| Database | Status |
|---|---|
| ELP trial-level dumps | Not required for Phase 1A; item means taken via SCOPE |
| Full SCOPE xlsx (~418 MB) | Downloaded to `phase1a/raw/scope/data_with_metadata.xlsx` when complete; analysis uses the smaller selected-variable CSV |
| Kuperman combined 51,715-word file | Available on same OSF node; Phase 1A uses the 31,124-word BRM file with PoS |

## Matching policy (all sources)

- Key = `strip` + `casefold` of orthographic form
- No fuzzy match, stemming, or lemmatization
- Hyphenated tokens match only exact forms
- Multi-word Lancaster items (space) generally unmatched in single-word DBs
- Glasgow: rows with parentheses (sense glosses) excluded
- Duplicate casefold keys: documented; non-null coalesce (SCOPE) or first-row keep (others)
