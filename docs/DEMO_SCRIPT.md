# P4 lab demo plan (about 8 minutes)

**Before the lab:** run `pip install -r requirements.txt`, then `python -m pytest -q` (all 17 should pass), then `streamlit run app/app.py` once at home so the models get built (about 1 minute, only the first time). Keep a terminal and the browser open side by side. Do NOT rerun RFE live; it takes about 32 minutes.

| Time | Who | What to show |
|---|---|---|
| 0:00-1:00 | Sweety | Problem: similar-score models can disagree, and papers are not always reproducible. Show the Study 1 audit table: all 10 numbers within 0.02 |
| 1:00-2:30 | Sweety | Open the terminal and run `python scripts/audit_study1.py` live. Explain the xgboost version finding (0.8333 vs 0.8187) and the recall mix-up (caret positive class = "0") |
| 2:30-4:00 | Sanskriti | Run `python scripts/run_study1_comparison.py` live (about 20 s), then `python -m pytest -q` |
| 4:00-6:00 | Sanskriti / Priyanshu | App, Case view: profile **R01**. 3 models say CVD and 1 says no CVD, so the warning shows. Then profile **H03**: all agree, so the consensus is shown. Then **What-if**: type 400 in Systolic_BP to show the error message, then 170 to show the live re-score |
| 6:00-7:00 | Ricardo | Test-set tab: 35.8% of cases get different labels, 60% among real CVD cases, and only 1.7% differ by 0.20 or more after calibration. Explain why both numbers matter |
| 7:00-8:00 | Priyanshu / Ricardo | Click Study 2 or 3 and show that it says "in progress" and is not mixed with Study 1. Go through the obstacle log rows O8-O10 and the next steps |

**Clearly working:** the Study 1 rerun, audit table, comparable-model selection, warnings, consensus rule, what-if scoring, input checks and tests.
**Planned / not working yet:** Studies 2 and 3 runs, the common-cutoff warning, cross-review of Study 1.
