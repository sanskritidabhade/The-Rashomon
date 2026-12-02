"""Study 2 (Guo et al. 2025) - rebuild the models from the paper text.

The authors did not share any model code. This script follows the Methods section:
  * cohort: NHANES 2007-2010, age over 40 (RIDAGEYR > 40), linked to 2019 mortality
  * drop mental-health variable (missing > 40%), random-forest imputation of the rest
  * standardise continuous variables
  * logistic regression, ridge, SVM, random forest, XGBoost
  * grid search with 10-fold cross-validation, ROC AUC on a held-out test set
  * Platt scaling of the XGBoost output, Brier score before/after
Things the paper does NOT say (our assumptions, written to the output):
  * train/test split ratio and seed -> 70/30 stratified, seed 2025 (plus 5 extra seeds)
  * which survey weight and how it is used -> main run unweighted; weighted run as a check
  * the grid values (Supplementary Table 4 not accessible to us) -> small grids below
  * whether imputation was fitted before or after the split -> before (as the text implies)

Usage: python rebuild_models.py <0708-0910data.csv> <raw_nhanes_dir> <out_dir> [--quick]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

DATA, RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
QUICK = "--quick" in sys.argv
OUT.mkdir(parents=True, exist_ok=True)
SEED = 2025

CONT = ["BMXBMI", "non_HDL", "LBXCRP", "RIDAGEYR", "INDFMPIR", "diet_score", "Sedentary_minutes",
        "drinks", "equal minutes", "LBXGH"]
CAT = ["hypertension_level", "RIAGENDR", "RIDRETH1", "DMDEDUC2", "diabetes_level", "MCQ300A", "MCQ300C",
       "physical_level", "sleep_level", "smoking_status", "MCQ220", "MCQ160C", "MCQ160F"]
FEATS = CONT + CAT
PAPER_TEST_AUC = {  # Table 2, testing cohort
    "all_cause": {"Logistic Regression": 0.852, "Ridge Regression": 0.852, "SVM": 0.849,
                  "Random Forest": 0.842, "XGBoost": 0.862},
    "cvd": {"Logistic Regression": 0.829, "Ridge Regression": 0.829, "SVM": 0.737,
            "Random Forest": 0.825, "XGBoost": 0.836},
}


def load_cohort():
    d = pd.read_csv(DATA, index_col=0)
    d = d[d["RIDAGEYR"] > 40].copy()
    demo = pd.concat([pd.read_sas(RAW / "DEMO_E.XPT"), pd.read_sas(RAW / "DEMO_F.XPT")])
    d = d.merge(demo[["SEQN", "WTMEC2YR"]], on="SEQN", how="left")
    d["y_all_cause"] = (d["mortstat"] == 1).astype(int)
    # NCHS 113-cause codes 054-068 (heart) and 070 (cerebrovascular) = UCOD_LEADING 1 and 5
    d["y_cvd"] = ((d["mortstat"] == 1) & d["ucod_leading"].isin([1, 5])).astype(int)
    return d


def impute(X, how):
    if how == "rf":
        imp = IterativeImputer(estimator=ExtraTreesRegressor(n_estimators=50, n_jobs=-1, random_state=SEED),
                               max_iter=5, random_state=SEED)
        Xi = pd.DataFrame(imp.fit_transform(X), columns=X.columns, index=X.index)
        for c in CAT:  # imputed categories are rounded back to valid codes
            Xi[c] = Xi[c].round().clip(X[c].min(), X[c].max())
        return Xi
    Xi = X.copy()
    Xi[CONT] = SimpleImputer(strategy="mean").fit_transform(X[CONT])
    Xi[CAT] = SimpleImputer(strategy="most_frequent").fit_transform(X[CAT])
    return Xi


def models():
    cv = StratifiedKFold(n_splits=3 if QUICK else 10, shuffle=True, random_state=SEED)
    g = lambda est, grid: GridSearchCV(est, grid, scoring="roc_auc", cv=cv, n_jobs=-1)
    return {
        "Logistic Regression": g(LogisticRegression(max_iter=2000), {"C": [0.01, 0.1, 1, 10]}),
        "Ridge Regression": g(RidgeClassifier(), {"alpha": [0.1, 1, 10, 100]}),
        "SVM": g(SVC(kernel="rbf"), {"C": [0.1, 1, 10], "gamma": ["scale", 0.01]}),
        "Random Forest": g(RandomForestClassifier(random_state=SEED, n_jobs=1),
                           {"n_estimators": [300], "max_depth": [6, 10, None], "min_samples_leaf": [1, 5, 20]}),
        "XGBoost": g(XGBClassifier(random_state=SEED, n_jobs=1, eval_metric="logloss", tree_method="hist"),
                     {"n_estimators": [200, 400], "max_depth": [2, 3, 4], "learning_rate": [0.03, 0.1],
                      "subsample": [0.8]}),
    }


def score(est, X):
    return est.predict_proba(X)[:, 1] if hasattr(est, "predict_proba") else est.decision_function(X)


def run(d, outcome, imp="rf", seed=SEED, weighted=False, which=None, test_size=0.3):
    X = impute(d[FEATS], imp)
    X[CONT] = StandardScaler().fit_transform(X[CONT])
    y = d[outcome].values
    w = d["WTMEC2YR"].fillna(d["WTMEC2YR"].median()).values
    Xtr, Xte, ytr, yte, wtr, wte = train_test_split(X, y, w, test_size=test_size, stratify=y, random_state=seed)
    res = []
    for name, gs in models().items():
        if which and name not in which:
            continue
        t0 = time.time()
        fit_kw = {"sample_weight": wtr / wtr.mean()} if weighted else {}
        gs.fit(Xtr, ytr, **fit_kw)
        s_tr, s_te = score(gs.best_estimator_, Xtr), score(gs.best_estimator_, Xte)
        row = {"outcome": outcome.replace("y_", ""), "model": name, "imputation": imp, "seed": seed,
               "weighted": weighted, "cv_auc_train": round(gs.best_score_, 4),
               "train_auc": round(roc_auc_score(ytr, s_tr), 4), "test_auc": round(roc_auc_score(yte, s_te), 4),
               "paper_test_auc": PAPER_TEST_AUC[outcome.replace("y_", "")][name],
               "best_params": json.dumps(gs.best_params_), "seconds": round(time.time() - t0, 1)}
        if name == "XGBoost":
            raw = CalibratedClassifierCV(gs.best_estimator_, method="sigmoid", cv=5).fit(Xtr, ytr)
            p_cal = raw.predict_proba(Xte)[:, 1]
            row.update(brier_uncal=round(brier_score_loss(yte, s_te), 4),
                       brier_platt=round(brier_score_loss(yte, p_cal), 4),
                       test_auc_platt=round(roc_auc_score(yte, p_cal), 4))
            if seed == SEED and imp == "rf" and not weighted:
                pd.DataFrame({"row_id": Xte.index, "y": yte, "p_uncal": s_te,
                              "p_platt": p_cal}).to_csv(OUT / f"test_predictions_xgb_{row['outcome']}.csv", index=False)
        res.append(row)
        print(row["outcome"], name, imp, seed, "weighted" if weighted else "", row["test_auc"],
              "(paper", row["paper_test_auc"], ")", row["seconds"], "s", flush=True)
    return res


if __name__ == "__main__":
    d = load_cohort()
    cohort = {"n": len(d), "deaths_all_cause": int(d.y_all_cause.sum()), "deaths_cvd": int(d.y_cvd.sum()),
              "mean_age": round(d.RIDAGEYR.mean(), 2), "male": int((d.RIAGENDR == 1).sum()),
              "mean_follow_up_years": round(d.follow_year.mean(), 2),
              "missing_share": d[FEATS + ["mental_level"]].isna().mean().round(3).to_dict()}
    json.dump(cohort, open(OUT / "cohort_check.json", "w"), indent=2)
    print(cohort["n"], cohort["deaths_all_cause"], cohort["deaths_cvd"])

    rows = []
    for oc in ["y_all_cause", "y_cvd"]:
        rows += run(d, oc)                                                      # main run
        rows += run(d, oc, imp="mean_mode")                                     # paper's comparison
        rows += run(d, oc, weighted=True, which=["Logistic Regression", "XGBoost"])  # survey weights check
        for s in [1, 2, 3, 4, 5]:                                               # split sensitivity
            rows += run(d, oc, seed=s, which=["XGBoost"])
    pd.DataFrame(rows).to_csv(OUT / "model_results.csv", index=False)
    print("saved", OUT / "model_results.csv")
