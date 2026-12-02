"""Rashomon check for Study 3 (UCI-derived heart disease diagnosis, Scientific Reports 2026).

Uses the authors' REAL combined data only ([2]combined_statslogExcluded.csv, 918 patients from
Cleveland, Hungary, Switzerland and Long Beach VA). No SMOTE/CTGAN rows, so every test case is a
real patient. Includes TabPFN (the paper's best model) next to the ensembles the paper used.
Needs the Study 3 environment (environment/study3_requirements.txt) because of TabPFN.
Run from the repo root:  python scripts/run_study3_comparison.py <path to authors' Drive folder>
"""
import os
import sys
from pathlib import Path

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier

os.environ["TABPFN_ALLOW_CPU_LARGE_DATASET"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rashomon.multi import compare  # noqa: E402

CANDIDATES = {
    "Logistic Regression": lambda pw: make_pipeline(StandardScaler(),
                                                    LogisticRegression(max_iter=3000, class_weight="balanced")),
    "Random Forest": lambda pw: RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                                       class_weight="balanced", random_state=123, n_jobs=-1),
    "XGBoost": lambda pw: XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                        scale_pos_weight=pw, random_state=123, n_jobs=2),
    "LightGBM": lambda pw: LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                                          class_weight="balanced", random_state=123, verbose=-1, n_jobs=2),
    "TabPFN": lambda pw: TabPFNClassifier(device="cpu", random_state=0),
}

if __name__ == "__main__":
    drive = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "study3"
    d = pd.read_csv(drive / "[2]combined_statslogExcluded.csv")
    X, y = d.drop(columns="target"), d["target"].values
    s = compare("study3_scirep_uci", "Heart disease present (1) or absent (0), UCI combined clinical data",
                X, y, CANDIDATES, ROOT / "outputs" / "study3", seed=232)
    print(f"comparable: {s['eligible_models']}  label disagreement {s['label_disagreement_rate']:.1%}")
