"""Decision rules fixed in P3 (Section 2.3).

All thresholds here are research conventions, NOT clinical thresholds.
"""
from __future__ import annotations

import numpy as np

# ---- constants frozen in P3 -------------------------------------------------
REPRO_TOLERANCE = 0.02      # absolute points (0.02 = 2 percentage points)
SIMILAR_PERF_TOL = 0.02     # model is "comparable" if within 0.02 of best validation AUROC
LABEL_CUTOFF = 0.50         # illustrative cutoff for labels
SPREAD_WARN = 0.20          # calibrated probability spread that triggers a warning
ECE_MAX = 0.10              # 10-bin expected calibration error limit
N_BINS = 10


# ---- reproduction status ----------------------------------------------------
def reproduction_status(reported: dict, reproduced: dict, protocol_match: bool = True,
                        tol: float = REPRO_TOLERANCE) -> str:
    """Classify a study as Fully / Partially / Not reproduced.

    reported, reproduced: {metric_name: value} for the predeclared main scores.
    Full     = every main score within tol AND protocol matches
    Partial  = some scores match, or all match but protocol changed
    Not      = no main score matches (or nothing could be run)
    """
    if not reproduced:
        return "Not reproduced"
    matches = [abs(reported[k] - reproduced[k]) <= tol + 1e-12
               for k in reported if k in reproduced and reproduced[k] is not None]
    if not matches or not any(matches):
        return "Not reproduced"
    if all(matches) and len(matches) == len(reported) and protocol_match:
        return "Fully reproduced"
    return "Partially reproduced"


# ---- comparable (Rashomon) set ----------------------------------------------
def eligible_models(val_scores: dict, tol: float = SIMILAR_PERF_TOL) -> list[str]:
    """Models whose validation score is within tol of the best one."""
    if not val_scores:
        return []
    best = max(val_scores.values())
    return sorted([m for m, s in val_scores.items() if best - s <= tol + 1e-12])


# ---- calibration --------------------------------------------------------------
def expected_calibration_error(y_true, prob, n_bins: int = N_BINS) -> float:
    y_true = np.asarray(y_true, dtype=float)
    prob = np.asarray(prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(prob, edges[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(prob[mask].mean() - y_true[mask].mean())
    return float(ece)


def brier(y_true, prob) -> float:
    y_true = np.asarray(y_true, dtype=float)
    prob = np.asarray(prob, dtype=float)
    return float(np.mean((prob - y_true) ** 2))


def passes_calibration(y_true, prob, prevalence: float) -> tuple[bool, dict]:
    """ECE <= 0.10 and Brier no worse than predicting the prevalence for everyone."""
    ece = expected_calibration_error(y_true, prob)
    b = brier(y_true, prob)
    b_base = brier(y_true, np.full(len(y_true), prevalence))
    ok = (ece <= ECE_MAX) and (b <= b_base)
    return ok, {"ece": round(ece, 4), "brier": round(b, 4), "brier_baseline": round(b_base, 4)}


# ---- per-case disagreement + consensus -----------------------------------------
def labels_from_scores(scores, cutoff: float = LABEL_CUTOFF):
    return (np.asarray(scores, dtype=float) >= cutoff).astype(int)


def case_decision(scores: dict, calibrated: dict | None, same_target: bool,
                  calibration_ok: dict | None) -> dict:
    """Apply the P3 warning + consensus rules to ONE case.

    scores       : {model: raw score used for the 0.5 label}
    calibrated   : {model: calibrated probability} or None
    same_target  : all models predict the same outcome/horizon
    calibration_ok: {model: bool} from held-out calibration checks
    """
    out = {"n_models": len(scores)}
    if not same_target:
        out.update(warning=False, consensus=None,
                   reason="Models predict different outcomes - they cannot be combined.")
        return out
    if len(scores) < 2:
        out.update(warning=False, consensus=None,
                   reason="Fewer than two comparable models - no disagreement check possible.")
        return out

    labels = labels_from_scores(list(scores.values()))
    label_split = bool(labels.min() != labels.max())
    out["labels"] = dict(zip(scores.keys(), labels.tolist()))
    out["label_split"] = label_split

    spread = None
    if calibrated:
        vals = np.array(list(calibrated.values()), dtype=float)
        spread = float(vals.max() - vals.min())
    out["spread"] = None if spread is None else round(spread, 4)
    big_spread = spread is not None and spread >= SPREAD_WARN - 1e-12
    out["warning"] = bool(label_split or big_spread)

    reasons = []
    if label_split:
        reasons.append("models fall on opposite sides of the 0.50 cutoff")
    if big_spread:
        reasons.append(f"calibrated probabilities differ by {spread:.2f} (>= {SPREAD_WARN:.2f})")

    # consensus mean only if >=2 models passed calibration
    if calibrated and calibration_ok:
        good = [m for m in calibrated if calibration_ok.get(m)]
        if len(good) >= 2:
            out["consensus"] = round(float(np.mean([calibrated[m] for m in good])), 4)
            out["consensus_models"] = good
        else:
            out["consensus"] = None
            reasons.append("fewer than two models passed the calibration check, so no average is shown")
    else:
        out["consensus"] = None
        reasons.append("no calibrated probabilities available, so no average is shown")
    out["reason"] = "; ".join(reasons) if reasons else "Models agree."
    return out


def disagreement_rate(score_matrix, cutoff: float = LABEL_CUTOFF) -> float:
    """Fraction of cases where at least two models give different labels.

    score_matrix: array (n_cases, n_models)
    """
    lab = labels_from_scores(score_matrix, cutoff)
    if lab.ndim != 2 or lab.shape[1] < 2:
        return 0.0
    return float((lab.min(axis=1) != lab.max(axis=1)).mean())
