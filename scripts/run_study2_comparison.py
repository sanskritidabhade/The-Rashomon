"""Rashomon check for Study 2 (NHANES 2007-2010, adults over 40, death during follow-up).

Uses the cohort rebuilt with the authors' preprocessing (data/study2/0708-0910data.csv) and the
paper's feature list. Two separate tasks: all-cause death and CVD death. Never combined.
Run from the repo root:  python scripts/run_study2_comparison.py
"""
import sys
from pathlib import Path

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rashomon.multi import compare  # noqa: E402

FEATS = ["BMXBMI", "non_HDL", "LBXCRP", "RIDAGEYR", "INDFMPIR", "diet_score", "Sedentary_minutes",
         "drinks", "equal minutes", "LBXGH", "hypertension_level", "RIAGENDR", "RIDRETH1", "DMDEDUC2",
         "diabetes_level", "MCQ300A", "MCQ300C", "physical_level", "sleep_level", "smoking_status",
         "MCQ220", "MCQ160C", "MCQ160F"]


def pipe(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


CANDIDATES = {
    "Logistic Regression": lambda pw: pipe(LogisticRegression(max_iter=3000, class_weight="balanced")),
    "Random Forest": lambda pw: pipe(RandomForestClassifier(n_estimators=500, min_samples_leaf=5,
                                                            class_weight="balanced_subsample",
                                                            n_jobs=-1, random_state=123)),
    "Random Forest (shallow)": lambda pw: pipe(RandomForestClassifier(n_estimators=500, max_depth=6,
                                                                      class_weight="balanced_subsample",
                                                                      n_jobs=-1, random_state=7)),
    "XGBoost (depth 3)": lambda pw: pipe(XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                                                       subsample=0.8, colsample_bytree=0.8,
                                                       scale_pos_weight=pw, random_state=123, n_jobs=2)),
    "XGBoost (depth 6)": lambda pw: pipe(XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                                       subsample=0.8, colsample_bytree=0.8,
                                                       scale_pos_weight=pw, random_state=123, n_jobs=2)),
    "LightGBM": lambda pw: pipe(LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31,
                                               class_weight="balanced", random_state=123, verbose=-1,
                                               n_jobs=2)),
    "SVM (RBF)": lambda pw: pipe(SVC(kernel="rbf", probability=True, class_weight="balanced",
                                     random_state=895)),
}

if __name__ == "__main__":
    d = pd.read_csv(ROOT / "data" / "study2" / "0708-0910data.csv", index_col=0)
    d = d[d["RIDAGEYR"] > 40].reset_index(drop=True)          # paper: adults over 40 -> n = 7,921
    X = d[FEATS]
    tasks = {
        "all_cause": ("Death from any cause during follow-up (NHANES linked mortality to 2019)",
                      (d["mortstat"] == 1).astype(int).values, ROOT / "outputs" / "study2"),
        "cvd": ("Death from heart or cerebrovascular disease during follow-up (UCOD_LEADING 1 or 5)",
                ((d["mortstat"] == 1) & d["ucod_leading"].isin([1, 5])).astype(int).values,
                ROOT / "outputs" / "study2" / "cvd"),
    }
    for key, (outcome, y, out) in tasks.items():
        print(key)
        s = compare(f"study2_bmc_mortality_{key}", outcome, X, y, CANDIDATES, out, seed=232)
        print(f"  comparable: {s['eligible_models']}  label disagreement {s['label_disagreement_rate']:.1%}")
