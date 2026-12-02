"""Audit tables for Studies 2 and 3: our numbers vs the paper, with the P3 decision rule.

Run from the repo root after the study runs:
    python scripts/audit_studies_2_3.py
Reads  studies/study2_bmc_mortality/results/model_results.csv
       studies/study3_scirep_uci/results/tabpfn_results.csv
Writes outputs/study2/reproduction_audit.csv, outputs/study3/reproduction_audit.csv
       and updates outputs/reproduction_status.csv
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rashomon import rules  # noqa: E402

TOL = rules.REPRO_TOLERANCE


def audit_study2():
    r = pd.read_csv(ROOT / "studies/study2_bmc_mortality/results/model_results.csv")
    main = r[(r.imputation == "rf") & (~r.weighted) & (r.seed == 2025)].copy()
    main["metric"] = "Test AUROC"
    main["abs_diff"] = (main.test_auc - main.paper_test_auc).abs().round(4)
    main["within_0.02"] = main.abs_diff <= TOL + 1e-12
    main["main_score"] = main.model == "XGBoost"
    out = main[["outcome", "model", "metric", "paper_test_auc", "test_auc", "abs_diff", "within_0.02",
                "main_score"]].rename(columns={"paper_test_auc": "paper", "test_auc": "reproduced"})
    (ROOT / "outputs/study2").mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / "outputs/study2/reproduction_audit.csv", index=False)
    xgb = main[main.model == "XGBoost"].set_index("outcome")
    reported = {k: float(xgb.loc[k, "paper_test_auc"]) for k in ["all_cause", "cvd"]}
    ours = {k: float(xgb.loc[k, "test_auc"]) for k in ["all_cause", "cvd"]}
    # protocol_match=False: no model code, and the split, weights and grid had to be assumed
    status = rules.reproduction_status(reported, ours, protocol_match=False)
    seeds = r[(r.model == "XGBoost") & (r.imputation == "rf") & (~r.weighted)]
    rng = seeds.groupby("outcome").test_auc.agg(["min", "max"]).round(4)
    note = (f"Cohort rebuilt exactly (n=7,921; 1,911 deaths; 585 CVD deaths). Models rebuilt from the paper text "
            f"(no model code). XGBoost AUROC over 6 split seeds: all-cause {rng.loc['all_cause','min']}-"
            f"{rng.loc['all_cause','max']}, CVD {rng.loc['cvd','min']}-{rng.loc['cvd','max']}. "
            f"Split ratio, survey weights and grid were not reported, so the protocol cannot be confirmed.")
    return status, reported, ours, note


def audit_study3():
    r = pd.read_csv(ROOT / "studies/study3_scirep_uci/results/tabpfn_results.csv")
    a = r[r.run == "A_authors_exact"].iloc[0]
    rows = [{"run": "Authors' notebook steps, same split (seed 123)", "model": "TabPFN", "metric": "Accuracy",
             "paper": 0.90, "reproduced": a.accuracy},
            {"run": "Authors' notebook steps, same split (seed 123)", "model": "TabPFN", "metric": "F1 (notebook output)",
             "paper": 0.9202, "reproduced": a.f1}]
    c = r[r.run == "C_split_first_real_test_only"]
    rows.append({"run": "Our check: split real data first, SMOTE on train only (mean of seeds)", "model": "TabPFN",
                 "metric": "Accuracy", "paper": 0.90, "reproduced": round(c.accuracy.mean(), 4)})
    out = pd.DataFrame(rows)
    out["abs_diff"] = (out.paper - out.reproduced).abs().round(4)
    out["within_0.02"] = out.abs_diff <= TOL + 1e-12
    out["main_score"] = [True, False, False]
    (ROOT / "outputs/study3").mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / "outputs/study3/reproduction_audit.csv", index=False)
    status = rules.reproduction_status({"acc": 0.90}, {"acc": float(a.accuracy)}, protocol_match=True)
    real = r[r.run == "A_authors_exact_real_rows_only"].iloc[0]
    note = (f"Same data, split and TabPFN version give accuracy {a.accuracy} (paper 0.90). But the split is done "
            f"after SMOTE and CTGAN: only {int(real.n_test)} of 309 test rows are real patients. Splitting the real "
            f"data first gives mean accuracy {round(c.accuracy.mean(), 4)}.")
    return status, a.accuracy, c.accuracy.mean(), note


if __name__ == "__main__":
    st = pd.read_csv(ROOT / "outputs/reproduction_status.csv")
    s2, rep2, ours2, note2 = audit_study2()
    s3, acc3, accc, note3 = audit_study3()
    st.loc[st.study_id == "study2_bmc_mortality", ["status", "main_scores_ours", "notes"]] = [
        s2, f"XGB AUROC {ours2['all_cause']} all-cause; {ours2['cvd']} CVD death", note2]
    st.loc[st.study_id == "study3_scirep_uci", ["status", "main_scores_ours", "notes"]] = [
        s3, f"TabPFN accuracy {acc3}", note3]
    st.to_csv(ROOT / "outputs/reproduction_status.csv", index=False)
    print(st[["study_id", "status", "main_scores_ours"]].to_string(index=False))
