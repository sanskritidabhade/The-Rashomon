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

## Remaining work
1. Download the NHANES 2007-2010 files and the public linked mortality files, then fix the paths.
2. Rebuild the cohort (adults 40+, target n = 7,921) and check the counts against the paper.
3. Rebuild the models from the paper's methods section, as two separate tasks (all-cause death and CVD death).
4. Compare test AUROC with 0.862 (all-cause) and 0.836 (CVD death).
