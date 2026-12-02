# P6 final demo plan (8 minutes + 2-5 minutes Q&A)

**Before class:** `pip install -r requirements.txt`, then `python -m pytest -q` (26 should pass), then `streamlit run app/app.py` once so the Study 1 models get built (about 1 minute, only the first time). Keep a terminal and the browser open side by side. Do NOT rerun the long jobs live: Study 1 feature selection (32 min), Study 2 model rebuild (~35 min), TabPFN (3-5 min per fit).

| Time | Who | Slide / what to show |
|---|---|---|
| 0:00-0:45 | Sweety | Slides 1-2: title, problem (can it be reproduced? do equally good models agree?), objectives |
| 0:45-1:30 | Priyanshu | Slide 3: the three papers and how they share code, the gap, our contribution |
| 1:30-2:30 | Sanskriti | Slide 4: two-track workflow, decision rules, app reads saved results only |
| 2:30-3:15 | Sweety | Demo: terminal `python scripts/audit_studies_2_3.py` then `python -m pytest -q` |
| 3:15-4:15 | Sanskriti + Sweety | App, Study 1: profile **R01** (3 say CVD, 1 says no, warning), **H03** (all agree, consensus shown), What-if: type 400 in Systolic_BP (error), then 170 (re-score) |
| 4:15-5:00 | Priyanshu | App, Study 2: All-cause tab (7 comparable models, 25.8% differ) vs CVD death tab (3 models, 27.7%, 58.9% of CVD deaths); Reproduction tab: 0.854 vs 0.862 and 0.808 vs 0.836; obstacle O12 (pandas 3) and O16 (seed range) |
| 5:00-6:00 | Ricardo | App, Study 3: TabPFN 0.9029 = notebook; obstacle O19: 123 of 309 test rows synthetic, real-only 0.866, leakage-free 0.886 |
| 6:00-7:15 | Priyanshu / Ricardo | Slides 6-7: reproduction table and disagreement numbers |
| 7:15-8:00 | Ricardo, Sweety | Slides 8-9: limitations, health informatics, lessons, team contributions, repo link |

**Clearly working:** all three reproductions (saved results), audit tables, comparable-model selection, warnings, consensus rule, what-if (Study 1), input checks, 26 tests.
**Not done / limits:** what-if for Studies 2 and 3, user testing, fairness view, Study 2 settings the paper did not report.
