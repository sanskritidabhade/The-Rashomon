# Study 3 - Hasan & Dhrubo 2026, Scientific Reports (lead: Ricardo)

## Artifact check (done for P4)
| Item | What we found |
|---|---|
| GitHub repo | Contains **only a README** (abstract plus two links). P2 cited github.com/KaziSakibHasan/CVD-AI-Research and P3 cited github.com/SakibHasanSimanto/CVD-AI-Research. Both exist and hold the same README. |
| Code | A single Google Colab notebook. It is not version-controlled, so the authors can change it at any time and there is no commit hash to pin. |
| Data | A Google Drive folder (authors' copies of the UCI Heart Disease data and combined datasets). It has no version or checksum. |
| Environment | Colab default runtime. Package versions are not stated. TabPFN, TabNet, FT-Transformer, CTGAN and DoWhy all need extra installs, and their APIs have changed between versions. |
| Target | Accuracy 0.90 for TabPFN in the neural-model comparison (Table 5), matched to the same experimental stream. |

## What we did for P5
- Followed the "Next:" links from the README notebook: a chain of **6 Colab notebooks**. TabPFN (Table 5) is in notebook 5. All 6 notebooks and 7 Drive files saved on 2026-12-01 with SHA-256 checksums (`authors_colab_2026-12-01/`, `data/study3/`).
- Environment from the notebook's own pip output: Python 3.11, tabpfn 2.0.8, torch 2.6.0, scikit-learn 1.6.1, pandas 2.2.2 (`environment/study3_requirements.txt`).
- `run_tabpfn.py` (about 25 min on 2 CPU cores):

| Run | Accuracy | Note |
|---|---|---|
| A. Authors' steps exactly (seed 123) | **0.9029** | paper 0.90, notebook 0.9029; F1 0.9202 = notebook |
| A, real patients in the test set only (186 rows) | 0.866 | |
| A, synthetic (SMOTE/CTGAN) test rows only (123 rows) | 0.959 | |
| B. Same pipeline, split seeds 1-3 | 0.896-0.903 | |
| C. Split real data first, SMOTE on train only (3 seeds) | mean 0.886 (0.859-0.913) | leakage-free |

**Status: Fully reproduced** (same number from the same code and data). But the split is done after oversampling, so synthetic copies of test patients can be in training; the leakage-free check is 0.014 lower and still inside 0.02.
