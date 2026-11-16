"""Rashomon comparison for Study 1 (NHANES 2017-2023, self-reported prevalent CVD).

This is our OWN controlled experiment (separate from the reproduction audit).
All candidate models share: same target, same features, same train/validation/test rows.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from . import rules
from .calibration import PlattCalibrator

SEED = 232
STUDY_ID = "study1_plos_nhanes"
OUTCOME = "Self-reported prevalent CVD (any of: heart failure, CHD, heart attack, stroke, angina)"


def load_study1(data_dir: Path):
    df = pd.read_csv(data_dir / "data_clean.csv")
    feat_file = data_dir / "rfe_features.txt"
    if feat_file.exists():
        feats = [f.strip() for f in feat_file.read_text().splitlines() if f.strip()]
    else:
        feats = [c for c in df.columns if c != "y"]
    return df, feats


def split(df: pd.DataFrame, seed: int = SEED):
    """Stratified 60 / 15 / 25 split. Test rows are never used for fitting or selection."""
    idx = np.arange(len(df))
    tr_val, test = train_test_split(idx, test_size=0.25, stratify=df["y"], random_state=seed)
    train, val = train_test_split(tr_val, test_size=0.20, stratify=df["y"].iloc[tr_val],
                                  random_state=seed)
    return train, val, test


def candidate_models(pos_weight: float) -> dict:
    """Five model families from the paper plus a few reasonable variants.
    Class imbalance handled with class weights (instead of ROSE) so that a 0.5 cutoff
    is meaningful, as in the paper's balanced training."""
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Random Forest": RandomForestClassifier(
            n_estimators=500, class_weight="balanced_subsample", min_samples_leaf=5,
            n_jobs=-1, random_state=123),
        "Random Forest (shallow)": RandomForestClassifier(
            n_estimators=500, class_weight="balanced_subsample", max_depth=6,
            n_jobs=-1, random_state=7),
        "XGBoost (paper settings)": XGBClassifier(
            n_estimators=300, max_depth=8, learning_rate=0.1, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="auc",
            random_state=123, n_jobs=2),
        "XGBoost (depth 3)": XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="auc",
            random_state=123, n_jobs=2),
        "LightGBM": LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=31, class_weight="balanced",
            random_state=123, verbose=-1, n_jobs=2),
        "SVM (RBF)": make_pipeline(
            StandardScaler(), SVC(kernel="rbf", probability=True, class_weight="balanced",
                                  random_state=895)),
    }


def run(data_dir: Path, out_dir: Path, model_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    df, feats = load_study1(data_dir)
    X, y = df[feats], df["y"].astype(int).values
    tr, va, te = split(df)
    prevalence = float(y[tr].mean())
    pos_weight = float((y[tr] == 0).sum() / (y[tr] == 1).sum())

    rows, raw_test, cal_test, calib_ok, cal_info, val_auc = [], {}, {}, {}, {}, {}
    for name, model in candidate_models(pos_weight).items():
        model.fit(X.iloc[tr], y[tr])
        s_val = model.predict_proba(X.iloc[va])[:, 1]
        s_te = model.predict_proba(X.iloc[te])[:, 1]
        cal = PlattCalibrator().fit(s_val, y[va])
        p_te = cal.predict(s_te)
        ok, info = rules.passes_calibration(y[te], p_te, prevalence)
        val_auc[name] = float(roc_auc_score(y[va], s_val))
        raw_test[name], cal_test[name] = s_te, p_te
        calib_ok[name], cal_info[name] = ok, info
        rows.append({
            "model": name,
            "val_auroc": round(val_auc[name], 4),
            "test_auroc": round(float(roc_auc_score(y[te], s_te)), 4),
            "test_accuracy_at_0.5": round(float(accuracy_score(y[te], s_te >= 0.5)), 4),
            "test_ece_calibrated": info["ece"],
            "test_brier_calibrated": info["brier"],
            "brier_baseline": info["brier_baseline"],
            "passes_calibration": ok,
        })
        joblib.dump({"name": name, "model": model, "calibrator": cal, "features": feats},
                    model_dir / f"{name.replace(' ', '_').replace('(', '').replace(')', '')}.joblib")

    elig = rules.eligible_models(val_auc)
    perf = pd.DataFrame(rows)
    perf["eligible"] = perf["model"].isin(elig)
    perf.to_csv(out_dir / "model_performance.csv", index=False)

    # paired test predictions (same held-out rows for every model)
    pred = pd.DataFrame({"row_id": te, "y": y[te]})
    for m in raw_test:
        pred[f"score::{m}"] = np.round(raw_test[m], 5)
        pred[f"calib::{m}"] = np.round(cal_test[m], 5)
    pred.to_csv(out_dir / "test_predictions.csv", index=False)

    S = np.column_stack([raw_test[m] for m in elig])
    P = np.column_stack([cal_test[m] for m in elig])
    spread = P.max(axis=1) - P.min(axis=1)
    lab = rules.labels_from_scores(S)
    split_mask = lab.min(axis=1) != lab.max(axis=1)
    warn_mask = split_mask | (spread >= rules.SPREAD_WARN)

    # pairwise label disagreement between eligible models
    pair = {}
    for i, a in enumerate(elig):
        for j, b in enumerate(elig):
            if j > i:
                pair[f"{a} vs {b}"] = round(float((lab[:, i] != lab[:, j]).mean()), 4)

    summary = {
        "study_id": STUDY_ID,
        "outcome": OUTCOME,
        "n_total": int(len(df)), "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
        "prevalence_train": round(prevalence, 4),
        "features": feats,
        "selection_rule": f"validation AUROC within {rules.SIMILAR_PERF_TOL} of the best",
        "best_val_auroc": round(max(val_auc.values()), 4),
        "eligible_models": elig,
        "label_disagreement_rate": round(float(split_mask.mean()), 4),
        "share_spread_ge_0.20": round(float((spread >= rules.SPREAD_WARN).mean()), 4),
        "share_warned": round(float(warn_mask.mean()), 4),
        "median_calibrated_spread": round(float(np.median(spread)), 4),
        "max_calibrated_spread": round(float(spread.max()), 4),
        "disagreement_among_true_cvd_cases": round(float(split_mask[y[te] == 1].mean()), 4),
        "pairwise_label_disagreement": pair,
        "calibration": cal_info,
        "calibration_ok": calib_ok,
    }
    (out_dir / "disagreement_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


