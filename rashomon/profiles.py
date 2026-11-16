"""Synthetic example profiles + scoring with the saved models.

Profiles are NOT real people. Random profiles sample every feature independently
from the training-set distribution (this breaks the link to any real NHANES row).
Hand-built profiles use training-set percentiles.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import rules
from .comparison import load_study1, split

ROOT = Path(__file__).resolve().parents[1]

# readable ranges used to validate user edits in the app (NFR4)
VALID_RANGES = {
    "Age": (18, 80), "BMI": (12, 70), "Waist_circ": (50, 180),
    "Systolic_BP": (70, 240), "Diastolic_BP": (30, 140),
    "Total_Cholesterol": (70, 450), "C_Reactive": (0, 150),
}


def make_profiles(df: pd.DataFrame, feats: list[str], train_idx, n_random: int = 8,
                  seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tr = df.iloc[train_idx][feats]
    profiles = []
    for i in range(n_random):
        row = {f: float(rng.choice(tr[f].values)) for f in feats}
        row["profile_id"], row["description"] = f"R{i+1:02d}", "Random synthetic mix of training values"
        profiles.append(row)

    def q(f, p):
        return float(tr[f].quantile(p)) if f in tr else None

    hand = [
        ("H01", "Younger adult, typical diet, normal readings", {"Age": 30}, 0.5),
        ("H02", "Middle-aged adult, all values near median", {"Age": 55}, 0.5),
        ("H03", "Older adult, high BP / waist / CRP, low nutrient intake",
         {"Age": 72, "Systolic_BP": q("Systolic_BP", .9), "Waist_circ": q("Waist_circ", .9),
          "C_Reactive": q("C_Reactive", .9)}, 0.2),
        ("H04", "Older adult, healthy readings, high nutrient intake", {"Age": 70}, 0.8),
        ("H05", "Borderline: age 60, slightly high BP", {"Age": 60, "Systolic_BP": 145}, 0.4),
    ]
    clinical = set(VALID_RANGES)
    for pid, desc, fixed, diet_q in hand:
        row = {}
        for f in feats:
            row[f] = q(f, diet_q) if f not in clinical else q(f, 0.5)
        for f, v in fixed.items():
            if f in row and v is not None:
                row[f] = float(v)
        row["profile_id"], row["description"] = pid, desc
        profiles.append(row)
    out = pd.DataFrame(profiles)
    return out[["profile_id", "description"] + feats]


def load_models(model_dir: Path) -> dict:
    models = {}
    for p in sorted(model_dir.glob("*.joblib")):
        b = joblib.load(p)
        models[b["name"]] = b
    return models


def score_profiles(profiles: pd.DataFrame, models: dict, summary: dict) -> pd.DataFrame:
    elig = summary["eligible_models"]
    ok = summary["calibration_ok"]
    recs = []
    for _, prof in profiles.iterrows():
        x = prof[models[elig[0]]["features"]].to_frame().T.astype(float)
        raw = {m: float(models[m]["model"].predict_proba(x)[:, 1][0]) for m in elig}
        cal = {m: float(models[m]["calibrator"].predict([raw[m]])[0]) for m in elig}
        d = rules.case_decision(raw, cal, same_target=True, calibration_ok=ok)
        for m in elig:
            recs.append({"profile_id": prof["profile_id"], "model": m,
                         "raw_score": round(raw[m], 4), "label_at_0.5": int(raw[m] >= 0.5),
                         "calibrated_prob": round(cal[m], 4),
                         "warning": d["warning"], "spread": d["spread"],
                         "consensus": d["consensus"], "reason": d["reason"]})
    return pd.DataFrame(recs)


