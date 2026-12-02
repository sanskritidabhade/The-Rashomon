#!/usr/bin/env bash
# Downloads every public file Study 2 needs (about 450 MB) into data/raw_nhanes_0710/
set -e
OUT=${1:-data/raw_nhanes_0710}
mkdir -p "$OUT"
for c in "2007:E" "2009:F"; do
  y=${c%%:*}; s=${c##*:}
  for f in DEMO ALQ BMX BPQ BPX CRP DIQ DPQ DR1IFF DR1TOT DR2IFF DR2TOT GHB GLU HDL MCQ OGTT PAQ SLQ SMQ TCHOL TRIGLY; do
    curl -s -f -L -o "$OUT/${f}_${s}.XPT" "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/$y/DataFiles/${f}_${s}.xpt"
  done
done
for p in 2007_2008 2009_2010; do
  curl -s -f -o "$OUT/NHANES_${p}_MORT_2019_PUBLIC.dat" "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHANES_${p}_MORT_2019_PUBLIC.dat"
done
for y in 0708 0910; do
  curl -s -f -L -o "$OUT/FPED_$y.xls" "https://www.ars.usda.gov/ARSUserFiles/80400530/apps/FPED_$y.xls"
done
echo "done: $(ls "$OUT" | wc -l) files in $OUT"
