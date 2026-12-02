"""Rashomon comparison for any study (used for Studies 2 and 3 in P5).

Same rules as Study 1 (rashomon/comparison.py):
  * every candidate uses the same target, the same features and the same rows
  * stratified 60 / 15 / 25 split; test rows are never used for fitting or selection
  * class-balanced training, so the 0.50 label cutoff is meaningful
  * Platt scaling fitted on validation rows only
  * comparable set = validation AUROC within 0.02 of the best (rules.eligible_models)
Only the summary and paired test predictions are saved (no what-if models).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from . import rules
from .calibration import PlattCalibrator


def split(y, seed: int):
    idx = np.arange(len(y))
    tr_val, te = train_test_split(idx, test_size=0.25, stratify=y, random_state=seed)
    tr, va = train_test_split(tr_val, test_size=0.20, stratify=y[tr_val], random_state=seed)
    return tr, va, te


def compare(study_id: str, outcome: str, X: pd.DataFrame, y: np.ndarray,
            candidates: dict[str, Callable], out_dir: Path, seed: int,
            fit_hook: Callable | None = None) -> dict:
    """candidates: {name: factory(pos_weight) -> unfitted model with fit/predict_proba}.
    fit_hook(name, model, Xtr, ytr) can replace the plain fit (e.g. for oversampling)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y).astype(int)
    tr, va, te = split(y, seed)
    prevalence = float(y[tr].mean())
    pos_weight = float((y[tr] == 0).sum() / (y[tr] == 1).sum())

    rows, raw_test, cal_test, calib_ok, cal_info, val_auc = [], {}, {}, {}, {}, {}
    for name, make in candidates.items():
        model = make(pos_weight)
        if fit_hook:
            fit_hook(name, model, X.iloc[tr], y[tr])
        else:
            model.fit(X.iloc[tr], y[tr])
        s_val = model.predict_proba(X.iloc[va])[:, 1]
        s_te = model.predict_proba(X.iloc[te])[:, 1]
        cal = PlattCalibrator().fit(s_val, y[va])
        p_te = cal.predict(s_te)
        ok, info = rules.passes_calibration(y[te], p_te, prevalence)
        val_auc[name] = float(roc_auc_score(y[va], s_val))
        raw_test[name], cal_test[name] = s_te, p_te
        calib_ok[name], cal_info[name] = ok, info
        rows.append({"model": name, "val_auroc": round(val_auc[name], 4),
                     "test_auroc": round(float(roc_auc_score(y[te], s_te)), 4),
                     "test_accuracy_at_0.5": round(float(accuracy_score(y[te], s_te >= 0.5)), 4),
                     "test_ece_calibrated": info["ece"], "test_brier_calibrated": info["brier"],
                     "brier_baseline": info["brier_baseline"], "passes_calibration": ok})
        print(f"  {name}: val AUROC {val_auc[name]:.4f}", flush=True)

    elig = rules.eligible_models(val_auc)
    perf = pd.DataFrame(rows)
    perf["eligible"] = perf["model"].isin(elig)
    perf.to_csv(out_dir / "model_performance.csv", index=False)

    pred = pd.DataFrame({"row_id": te, "y": y[te]})
    for m in raw_test:
        pred[f"score::{m}"] = np.round(raw_test[m], 5)
        pred[f"calib::{m}"] = np.round(cal_test[m], 5)
    pred.to_csv(out_dir / "test_predictions.csv", index=False)

    S = np.column_stack([raw_test[m] for m in elig])
    P = np.column_stack([cal_test[m] for m in elig])
    spread = P.max(axis=1) - P.min(axis=1)
    lab = rules.labels_from_scores(S)
    split_mask = lab.min(axis=1) != lab.max(axis=1) if len(elig) > 1 else np.zeros(len(te), bool)
    warn_mask = split_mask | (spread >= rules.SPREAD_WARN)
    pair = {f"{a} vs {b}": round(float((lab[:, i] != lab[:, j]).mean()), 4)
            for i, a in enumerate(elig) for j, b in enumerate(elig) if j > i}

    summary = {
        "study_id": study_id, "outcome": outcome, "seed": seed,
        "n_total": int(len(y)), "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
        "prevalence_train": round(prevalence, 4), "features": list(X.columns),
        "selection_rule": f"validation AUROC within {rules.SIMILAR_PERF_TOL} of the best",
        "best_val_auroc": round(max(val_auc.values()), 4), "eligible_models": elig,
        "label_disagreement_rate": round(float(split_mask.mean()), 4),
        "share_spread_ge_0.20": round(float((spread >= rules.SPREAD_WARN).mean()), 4),
        "share_warned": round(float(warn_mask.mean()), 4),
        "median_calibrated_spread": round(float(np.median(spread)), 4),
        "max_calibrated_spread": round(float(spread.max()), 4),
        "disagreement_among_true_cvd_cases": round(float(split_mask[y[te] == 1].mean()), 4),
        "pairwise_label_disagreement": pair, "calibration": cal_info, "calibration_ok": calib_ok,
    }
    (out_dir / "disagreement_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
