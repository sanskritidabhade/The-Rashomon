# The Rashomon

**The Rashomon Effect in Cardiovascular Risk Prediction: A Reproducibility Study and Consensus Model Prototype**
COMP 4310 Web Health Informatics, Lakehead University. Team: Sweety Das, Priyanshu Naik, Sanskriti Dabhade, Ricardo Andrade

We are checking two things:

1. **Reproduction:** can recent CVD machine-learning papers be rerun from what the authors shared, and do we get the same numbers?
2. **Rashomon check:** when several models score almost the same overall, do they give the same answer for the same person?

The web app shows both: each model's prediction for a synthetic sample person, a warning when the models disagree, and the reproduction evidence for that study.

> Research demo only. This is not a medical tool. All profiles in the app are synthetic, and no personal data is collected.

---

## Current status (P4)

| Study | Lead | Status |
|---|---|---|
| 1. NHANES 2017–2023, self-reported CVD (PLOS ONE 2025) | Sweety | Authors' R code rerun end to end. Audit table and Rashomon comparison done, and the study is live in the app |
| 2. NHANES 2007–2010 mortality (BMC Public Health 2025) | Priyanshu | In progress. Artifact check done (preprocessing notebooks only, no model code) |
| 3. UCI-derived CVD diagnosis (Scientific Reports 2026) | Ricardo | In progress. Artifact check done (GitHub repo holds only a README; the code is in Colab and the data in Google Drive) |
| App, manifests, decision rules, tests | Sanskriti | Working for Study 1. Studies 2 and 3 appear as "in progress" in the app |

Results are in `outputs/`. The obstacle log is `outputs/obstacle_log.csv`.

---

## Repository layout

```
manifests/                 one JSON per study: outcome, data, code source, reported scores (FR1)
studies/study1_plos_nhanes/
    original/              authors' R scripts, unedited (commit 21e4428)
    run_original.sh        reruns the authors' code (only fixes the folder layout)
    results/               metrics from our rerun + sessionInfo + SHAP/LIME figures
studies/study2_bmc_mortality/, studies/study3_scirep_uci/   notes for the studies in progress
rashomon/                  our Python code
    rules.py               P3 decision rules: reproduction status, eligibility, warnings, consensus
    comparison.py          trains comparable models on the same rows, measures disagreement
    calibration.py         Platt scaling (fitted on validation rows only)
    profiles.py            synthetic profiles and scoring with saved models
scripts/
    run_study1_comparison.py   builds models/, outputs/study1/*
    audit_study1.py            compares our rerun with the paper -> reproduction_audit.csv
app/app.py                 Streamlit demo
data/study1/               cleaned public NHANES table made by the authors' pipeline + RFE feature list
models/study1/             saved models, built on first start (not stored in git)
outputs/                   all CSV/JSON results (FR8)
tests/                     unit and regression tests (E2–E5)
environment/               R package list and setup script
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
