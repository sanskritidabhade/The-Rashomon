#!/usr/bin/env bash
# Re-run the AUTHORS' R code for Study 1 (Ahiduzzaman & Hasan, PLOS ONE 2025).
#
# What this does:
#   1. clones the authors' repo (code + NHANES .xpt files) at the commit we tested
#   2. puts files in the folder layout the scripts expect (scripts/, data/raw/)
#      -> this is the ONLY change; the R code itself is not edited
#   3. runs 01 -> 05 and copies the outputs into results/ and ../../data/study1/
#
# Requirements: R >= 4.3 with packages listed in environment/R_packages.txt
# Usage (from repo root):  bash studies/study1_plos_nhanes/run_original.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
WORK="$HERE/work"
AUTHOR_REPO="https://github.com/ahiduzzaman28/nhanes-cvd-ml"
AUTHOR_COMMIT="21e4428cc1f234cc9294867e3f62193bd3d42db6"

if [ ! -d "$HERE/author_repo" ]; then
  git clone "$AUTHOR_REPO" "$HERE/author_repo"
fi
git -C "$HERE/author_repo" checkout -q "$AUTHOR_COMMIT"

rm -rf "$WORK"; mkdir -p "$WORK/scripts" "$WORK/data/raw"
cp "$HERE"/author_repo/*.R "$WORK/scripts/"          # scripts call source("scripts/00_setup.R")
cp "$HERE"/author_repo/Data/*.xpt "$WORK/data/raw/"   # scripts read data/raw/, repo ships Data/

cd "$WORK"
for s in 01_load_merge_nhanes 02_missingness_outcome_impute 03_split_rfe_balance 04_train_models; do
  echo "=== $s  ($(date))"
  start=$(date +%s)
  Rscript "scripts/$s.R" > "log_$s.txt" 2>&1 || { echo "FAILED: $s (see work/log_$s.txt)"; exit 1; }
  echo "    done in $(( $(date +%s) - start )) s"
done
# 05 fails with shapviz >= 0.10 ("argument X_pred is missing"). Try the original first,
# then our one-line patched copy (X = ... -> X_pred = ...). Logged as obstacle O4.
if ! Rscript scripts/05_explainability.R > log_05_explainability.txt 2>&1; then
  echo "05 original failed (see log) - running patched copy"
  cp "$HERE/05_explainability_patched.R" scripts/
  Rscript scripts/05_explainability_patched.R > log_05_patched.txt 2>&1
fi

mkdir -p "$HERE/results" "$ROOT/data/study1"
cp output/tables/metrics_test.csv "$HERE/results/metrics_test_reproduced.csv"
cp data/processed/data_clean.csv "$ROOT/data/study1/data_clean.csv"
Rscript -e 'o <- readRDS("data/processed/splits_rfe_rose.rds"); writeLines(o$selected_features, "selected_features.txt")'
cp selected_features.txt "$ROOT/data/study1/rfe_features.txt"
cp figures/main/*.png "$HERE/results/" 2>/dev/null || true
Rscript -e 'sessionInfo()' > "$HERE/results/sessionInfo.txt"
echo "Finished. Next: python scripts/audit_study1.py"
