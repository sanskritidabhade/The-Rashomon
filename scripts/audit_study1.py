"""Step 3: compare our rerun of the authors' R code with the published numbers.

Usage: python scripts/audit_study1.py
Reads studies/study1_plos_nhanes/results/metrics_test_reproduced.csv (authors' script output)
Writes outputs/study1/reproduction_audit.csv and adds a row to outputs/reproduction_status.csv
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rashomon import rules  # noqa: E402

# Published test-set values (Ahiduzzaman & Hasan 2025, PLOS ONE, results table)
PAPER = {
    "XGBoost":             {"Accuracy": 0.8216, "AUC": 0.8082},
    "Random Forest":       {"Accuracy": 0.7994, "AUC": 0.8139},
    "Logistic Regression": {"Accuracy": 0.7008, "AUC": 0.8065},
    "LightGBM":            {"Accuracy": 0.8120, "AUC": 0.8066},
    "SVM":                 {"Accuracy": 0.7548, "AUC": 0.7977},
}
# Predeclared main scores (frozen in P3, Section 2.3)
MAIN = {"XGBoost Accuracy": ("XGBoost", "Accuracy"), "Random Forest AUC": ("Random Forest", "AUC")}


def audit(metrics_csv: Path, run_label: str):
    ours = pd.read_csv(metrics_csv).set_index("Model")
    rows = []
    for model, vals in PAPER.items():
        for metric, pub in vals.items():
            rep = float(ours.loc[model, metric])
            rows.append({"run": run_label, "model": model, "metric": metric, "paper": pub,
                         "reproduced": round(rep, 4), "abs_diff": round(abs(rep - pub), 4),
                         "within_0.02": abs(rep - pub) <= rules.REPRO_TOLERANCE,
                         "main_score": f"{model} {metric}" in MAIN})
    df = pd.DataFrame(rows)
    reported = {k: PAPER[m][met] for k, (m, met) in MAIN.items()}
    reproduced = {k: float(ours.loc[m, met]) for k, (m, met) in MAIN.items()}
    return df, reported, reproduced


if __name__ == "__main__":
    res = ROOT / "studies" / "study1_plos_nhanes" / "results"
    out = ROOT / "outputs" / "study1"
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    status_rows = []
    for f, label, protocol in [
            ("metrics_test_reproduced.csv", "Run A: authors' code, xgboost 1.7.11.1", True),
            ("metrics_test_xgboost3.csv", "Run B: authors' code, xgboost 3.2.1.1", True)]:
        if (res / f).exists():
            df, rep, ours = audit(res / f, label)
            frames.append(df)
            status = rules.reproduction_status(rep, ours, protocol_match=protocol)
            print(label, "->", status)
            status_rows.append({"run": label, "status": status,
                                "all_10_within_0.02": bool(df["within_0.02"].all()),
                                "max_abs_diff": df["abs_diff"].max()})
            print(df.to_string(index=False))
    if frames:
        pd.concat(frames).to_csv(out / "reproduction_audit.csv", index=False)
        pd.DataFrame(status_rows).to_csv(out / "reproduction_runs_summary.csv", index=False)
        print(pd.DataFrame(status_rows).to_string(index=False))
