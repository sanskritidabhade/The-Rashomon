# Study 2 - Guo et al. 2025, BMC Public Health (lead: Priyanshu)

## Artifact check (done for P4)
Repo: https://github.com/star445192445/Process-NHANES-raw-data (commit ca00a22)

| Item | What we found |
|---|---|
| Model code | **Not shared.** The repo only covers preprocessing (one notebook per variable group). XGBoost/RF/SVM training, tuning and evaluation must be rebuilt from the paper text. |
| Data | Public NHANES 2007-08 and 2009-10 files plus the NCHS linked mortality files. Not included in the repo. |
| Paths | Hard-coded Windows paths (`E:/work/Paper/NHANES/...`) in every notebook. These must be edited before anything runs. |
| Extra inputs | Diet notebooks read USDA FPED files (`FPED_0708.xls`, `FPED_0910.xls`), which are not part of NHANES. Mortality is read from an already converted CSV (`NHANES_07-08_mortality.csv`), but the conversion step is not shared. |
| Environment | No requirements file. Notebooks were saved with two different Python versions (3.9.13 and 3.12.4). |
| Documentation | Variable comments are in Chinese. The README gives the run order only. |
| Intermediate files | Each step writes Excel files that the next step reads. |

## What we did for P5
| Step | Script | Result |
|---|---|---|
| Download raw public data (44 NHANES files, 2 mortality files, 2 FPED files) | `download_data.sh` | ~450 MB |
| Convert the mortality .dat files (step not shared by authors) | `convert_mortality.py` | 1,126 + 861 deaths among eligible adults |
| Authors' 31 notebooks as one script (paths + pandas-3-safe edits only) | `original_logic.py` | `data/study2/0708-0910data.csv` (12,729 rows) |
| Cohort: adults over 40 | inside `rebuild_models.py` | **n = 7,921, 1,911 deaths, 585 CVD deaths, mean age 60.79, 3,866 men, follow-up 9.75 y: all equal to the paper** |
| Models rebuilt from the Methods text | `rebuild_models.py` | `results/model_results.csv` |

Run order (Python 3.12, `environment/study2_requirements.txt`):
```bash
bash studies/study2_bmc_mortality/download_data.sh data/raw_nhanes_0710
python studies/study2_bmc_mortality/convert_mortality.py data/raw_nhanes_0710 studies/study2_bmc_mortality/work/mortality
python studies/study2_bmc_mortality/original_logic.py data/raw_nhanes_0710 studies/study2_bmc_mortality/work/mortality data/study2
python studies/study2_bmc_mortality/rebuild_models.py data/study2/0708-0910data.csv data/raw_nhanes_0710 studies/study2_bmc_mortality/results   # ~35 min on 2 cores
```

## Main result (test AUROC, our main seed decided before running)
| Outcome | Model | Paper | Ours | Diff |
|---|---|---|---|---|
| All-cause death | XGBoost (main) | 0.862 | 0.854 | 0.008 |
| CVD death | XGBoost (main) | 0.836 | 0.808 | 0.028 |

XGBoost over 6 split seeds: all-cause 0.851-0.862, CVD 0.808-0.850. Platt scaling did not improve the Brier score in our runs (paper says it did).
**Status: Partially reproduced** (one main score inside 0.02, one outside; protocol could not be confirmed because the split, weights and grid were not reported).
