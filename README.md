# The Rashomon

**The Rashomon Effect in Cardiovascular Risk Prediction: A Reproducibility Study and Consensus Model Prototype**
(2026F) COMP-4310-FA Web Health Informatics, Lakehead University. Instructor: Saikat Mondal. TAs: Gabriela Cristina Cardoso de Sousa, Anisha Hiwale.  
Team: Sweety Das, Priyanshu Naik, Sanskriti Dabhade, Ricardo Andrade

We are checking two things:

1. **Reproduction:** can recent CVD machine-learning papers be rerun from what the authors shared, and do we get the same numbers?
2. **Rashomon check:** when several models score almost the same overall, do they give the same answer for the same person?

The web app shows both: each model's prediction for a synthetic sample person, a warning when the models disagree, and the reproduction evidence for that study.

> Research demo only. This is not a medical tool. All profiles in the app are synthetic, and no personal data is collected.

---

## Final status (P5)

| Study | Lead | Main score: paper vs ours | Status | Rashomon check (test set) |
|---|---|---|---|---|
| 1. NHANES 2017–2023, self-reported CVD (PLOS ONE 2025) | Sweety | XGB accuracy 0.8216 vs 0.8333; RF AUROC 0.8139 vs 0.8139 | Fully reproduced (all 10 values within 0.02) | 4 comparable models; labels differ on ~36% of cases, 60% of real CVD cases |
| 2. NHANES 2007–2010 mortality (BMC Public Health 2025) | Priyanshu | XGB AUROC all-cause 0.862 vs 0.854; CVD death 0.836 vs 0.808 | Partially reproduced (no model code; CVD score outside 0.02; split/weights not reported) | All-cause: 7 comparable, 25.8% differ; CVD death: 3 comparable, 27.7% differ (58.9% of real CVD deaths) |
| 3. UCI-derived CVD diagnosis (Scientific Reports 2026) | Ricardo | TabPFN accuracy 0.90 vs 0.9029 | Fully reproduced, with a leakage warning (split done after SMOTE/CTGAN) | 4 comparable models on real patients only; 6.1% differ |
| App, manifests, decision rules, tests | Sanskriti | – | All three studies in the app; 26 tests pass | – |

Results are in `outputs/`. The obstacle log (20 entries) is `outputs/obstacle_log.csv`. Per-study details: `studies/*/NOTES.md`.

---

## Repository layout

```
manifests/                 one JSON per study: outcome, data, code source, reported scores (FR1)
studies/study1_plos_nhanes/
    original/              authors' R scripts, unedited (commit 21e4428)
    run_original.sh        reruns the authors' code (only fixes the folder layout)
    results/               metrics from our rerun + sessionInfo + SHAP/LIME figures
studies/study2_bmc_mortality/
    download_data.sh       downloads the public NHANES 2007-2010, mortality and FPED files
    convert_mortality.py   linked mortality .dat -> CSV (step the authors did not share)
    original_logic.py      the authors' 31 preprocessing notebooks as one script (paths changed only)
    rebuild_models.py      models rebuilt from the paper text (no model code shared)
    results/               our model results, cohort check, XGBoost test predictions
studies/study3_scirep_uci/
    authors_colab_2026-12-01/   dated copies of the authors' 6 Colab notebooks + checksums
    run_tabpfn.py          repeats the authors' TabPFN steps + seed and leakage checks
    results/               TabPFN results
rashomon/                  our Python code
    rules.py               P3 decision rules: reproduction status, eligibility, warnings, consensus
    comparison.py          trains comparable models on the same rows, measures disagreement (Study 1)
    multi.py               the same comparison for any study (Studies 2 and 3)
    calibration.py         Platt scaling (fitted on validation rows only)
    profiles.py            synthetic profiles and scoring with saved models
scripts/
    run_study1_comparison.py   builds models/, outputs/study1/*
    audit_study1.py            compares our rerun with the paper -> reproduction_audit.csv
    run_study2_comparison.py   Rashomon check for Study 2 (all-cause and CVD death) -> outputs/study2/
    run_study3_comparison.py   Rashomon check for Study 3 (real patients, includes TabPFN) -> outputs/study3/
    audit_studies_2_3.py       audit tables + status for Studies 2 and 3
app/app.py                 Streamlit demo
data/study1/               cleaned public NHANES table made by the authors' pipeline + RFE feature list
data/study2/               table made by the authors' preprocessing (NHANES 2007-2010 + mortality)
data/study3/               authors' copies of the UCI data from their Google Drive + checksums
models/study1/             saved models, built on first start (not stored in git)
outputs/                   all CSV/JSON results (FR8)
tests/                     unit and regression tests (E2–E5)
environment/               R package list and setup script; pinned Python versions for Studies 2 and 3
```

---

## How to run

### 0. Install
```bash
pip install -r requirements.txt          # Python 3.11+
bash environment/setup_R.sh              # only needed for step 1 (R >= 4.3)
```

### 1. Rerun the authors' Study 1 code (about 35–45 min, mostly RFE)
```bash
bash studies/study1_plos_nhanes/run_original.sh
python scripts/audit_study1.py
```
This step clones the authors' repo, which includes the public NHANES `.xpt` files, so no separate data download is needed. Its outputs (the cleaned table and the RFE feature list) are saved in `data/study1/`.

### 1b. Study 2 (Python 3.12, `environment/study2_requirements.txt`, about 40 min)
See `studies/study2_bmc_mortality/NOTES.md` for the four commands (download, convert, preprocess, rebuild models).

### 1c. Study 3 (Python 3.11, `environment/study3_requirements.txt`, about 25 min on CPU)
```bash
python studies/study3_scirep_uci/run_tabpfn.py data/study3 studies/study3_scirep_uci/results
python scripts/run_study3_comparison.py data/study3
```
The first TabPFN run downloads its model weights (29 MB) from Hugging Face.

### 1d. Study 2 Rashomon check and audit tables (main environment, about 2 min)
```bash
python scripts/run_study2_comparison.py
python scripts/audit_studies_2_3.py
```

### 2. Rashomon comparison (about 20 s to 1 min)
```bash
python scripts/run_study1_comparison.py
```
This builds the models in `models/study1/`. Saved model files only load on the same Python and library versions that made them, so they are **not** stored in the repo. The app and the tests run this step automatically the first time they start on a new computer.

### 3. Tests
```bash
python -m pytest -q
```

### 4. Demo app
```bash
streamlit run app/app.py
```
Then open http://localhost:8501. On the first start on a new computer, the app shows "building the Study 1 models" for about a minute, then loads normally.

---

## Data
- NHANES 2007-2010 and the NCHS linked mortality public-use files (Study 2) and the USDA FPED tables are public. `data/study2/` keeps the NHANES respondent number (SEQN) because the mortality link needs it; it is not a personal identifier outside NHANES.
- The UCI heart disease data (Study 3) is public; we keep the authors' Drive copies with SHA-256 checksums taken on 2026-12-01.
- NHANES is public data from the CDC (https://www.cdc.gov/nchs/nhanes). The authors' repo ships the raw `.xpt` files we used.
- `data/study1/data_clean.csv` is the output of the authors' cleaning script (12,382 adults, 40 predictors plus outcome `y`). It contains no names or IDs; the `SEQN` respondent number is dropped by the authors' script.
- The app only shows **synthetic** profiles. Random profiles sample each feature on its own from the training data, so a profile is not any real person.

## Decision rules (fixed in P3)
- **Reproduction:** fully reproduced = every predeclared main score is within **0.02 absolute** of the paper and the protocol matches. Partially reproduced = some scores match, or the numbers match but the protocol changed. Not reproduced = no main score matches.
- **Comparable models:** validation AUROC within **0.02** of the best model, using the same target, features and held-out rows.
- **Warning:** models fall on opposite sides of **0.50**, or their calibrated probabilities differ by **≥ 0.20**.
- **Consensus mean:** only shown when 2 or more models share the outcome and pass calibration (10-bin ECE ≤ 0.10 and Brier ≤ the prevalence baseline). Calibration is fitted on validation rows, never on test rows.

These cutoffs are research conventions, not clinical thresholds.

## Sources
- Ahiduzzaman & Hasan (2025) PLOS ONE 20(11): e0335915. Code: https://github.com/ahiduzzaman28/nhanes-cvd-ml
- Guo et al. (2025) BMC Public Health 25:319. Code: https://github.com/star445192445/Process-NHANES-raw-data
- Hasan & Dhrubo (2026) Scientific Reports 16:15452. Code: https://github.com/SakibHasanSimanto/CVD-AI-Research
- Mondal & Roy (2024) JSS 217:112158 (obstacle categories)
- Riley et al. (2023) BMC Medicine 21:502 (prediction instability)
