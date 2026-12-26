#!/usr/bin/env bash
# Re-download Phase 1A raw sources into phase1a/raw/.
# Run from repository root. Requires network.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RAW="$ROOT/phase1a/raw"
mkdir -p "$RAW"/{kuperman_aoa,brysbaert_prevalence,subtlex_us,glasgow_norms,scope}

curl -L --fail -o "$RAW/kuperman_aoa/AoA_ratings_Kuperman_et_al_BRM_with_PoS.xlsx" \
  "https://osf.io/download/vb9je/"
curl -L --fail -o "$RAW/brysbaert_prevalence/English_Word_Prevalences.xlsx" \
  "https://osf.io/download/nbu9e/"
curl -L --fail -o "$RAW/subtlex_us/SUBTLEX_US_PoS_Zipf.xlsx" \
  "https://osf.io/download/7wx25/"
curl -L --fail -o "$RAW/subtlex_us/license.txt" \
  "https://osf.io/download/eb2cq/"
curl -L --fail -o "$RAW/glasgow_norms/Glasgow_Norms.csv" \
  "https://raw.githubusercontent.com/jasp-stats/jasp-data-library/main/Glasgow%20Norms/Glasgow%20Norms.csv"
curl -L --fail -o "$RAW/glasgow_norms/Glasgow_Norms_ESM.csv" \
  "https://static-content.springer.com/esm/art%3A10.3758%2Fs13428-018-1099-3/MediaObjects/13428_2018_1099_MOESM2_ESM.csv"
curl -L --fail -o "$RAW/glasgow_norms/GlasgowNorms_OSF.xlsx" \
  "https://osf.io/download/ud367/"

# SCOPE selected variables (words-only). Variable list must match analysis needs.
curl -L --fail -o "$RAW/scope/scope_lancaster_query.csv" \
  -X POST "https://sc.edu/scopedb/postback/search.php" \
  -H "Referer: https://sc.edu/study/colleges_schools/artsandsciences/psychology/research_clinical_facilities/scope/search.php" \
  -F "radmethod=A" \
  -F "radselect=W" \
  -F "variables[]=AoA_Kuper" \
  -F "variables[]=Prevalence_Brys" \
  -F "variables[]=Fam_Glasgow" \
  -F "variables[]=OLD20" \
  -F "variables[]=Orth_N" \
  -F "variables[]=NPhon" \
  -F "variables[]=NSyll" \
  -F "variables[]=NMorph" \
  -F "variables[]=Phon_N" \
  -F "variables[]=LexicalD_RT_V_ELP" \
  -F "variables[]=LexicalD_ACC_V_ELP" \
  -F "variables[]=NLett" \
  -F "variables[]=CD_SUBTLEXUS" \
  -F "variables[]=Freq_SUBTLEXUS_Zipf"

# Optional full SCOPE dump (~418 MB)
# curl -L --fail -o "$RAW/scope/data_with_metadata.xlsx" \
#   "https://sc.edu/scopedb/fulldb/data_with_metadata.xlsx"

(cd "$RAW" && shasum -a 256 \
  kuperman_aoa/AoA_ratings_Kuperman_et_al_BRM_with_PoS.xlsx \
  brysbaert_prevalence/English_Word_Prevalences.xlsx \
  subtlex_us/SUBTLEX_US_PoS_Zipf.xlsx \
  subtlex_us/license.txt \
  glasgow_norms/Glasgow_Norms_ESM.csv \
  glasgow_norms/Glasgow_Norms.csv \
  glasgow_norms/GlasgowNorms_OSF.xlsx \
  scope/scope_lancaster_query.csv \
  > SHA256SUMS)

echo "Done. Wrote $RAW/SHA256SUMS"
