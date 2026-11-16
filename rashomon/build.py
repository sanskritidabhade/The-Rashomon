"""Build (or rebuild) the Study 1 models and every output the app reads.

Saved model files (.joblib) only load on the same Python + library versions that
made them. So we record those versions next to the models; if the app finds a
different setup (e.g. a teammate's laptop), it rebuilds everything once (~1 min).
The rebuild also rewrites the output files, so the app's stored numbers always
come from the same models it loads.
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAMP = ROOT / "models" / "study1" / "versions.json"


def current_versions() -> dict:
    import joblib
    import lightgbm
    import numpy
    import sklearn
    import xgboost
    return {"python": platform.python_version(), "platform": sys.platform,
            "numpy": numpy.__version__, "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__,
            "joblib": joblib.__version__}


def models_ok() -> bool:
    """True if saved models exist, were built on this exact setup, and load."""
    if not STAMP.exists():
        return False
    try:
        if json.loads(STAMP.read_text()) != current_versions():
            return False
        from .profiles import load_models
        summary = json.loads((ROOT / "outputs" / "study1" / "disagreement_summary.json").read_text())
        models = load_models(ROOT / "models" / "study1")
        return all(m in models for m in summary["eligible_models"])
    except Exception:
        return False


def build_all(verbose: bool = True) -> dict:
    from . import comparison, profiles
    out = ROOT / "outputs" / "study1"
    model_dir = ROOT / "models" / "study1"
    model_dir.mkdir(parents=True, exist_ok=True)
    for old in model_dir.glob("*.joblib"):
        old.unlink()
    summary = comparison.run(ROOT / "data" / "study1", out, model_dir)
    df, feats = comparison.load_study1(ROOT / "data" / "study1")
    tr, _, _ = comparison.split(df)
    prof = profiles.make_profiles(df, feats, tr)
    prof.to_csv(out / "synthetic_profiles.csv", index=False)
    preds = profiles.score_profiles(prof, profiles.load_models(model_dir), summary)
    preds.to_csv(out / "synthetic_predictions.csv", index=False)
    STAMP.write_text(json.dumps(current_versions(), indent=2))
    if verbose:
        print(json.dumps({k: summary[k] for k in (
            "n_test", "eligible_models", "label_disagreement_rate", "share_spread_ge_0.20",
            "share_warned", "disagreement_among_true_cvd_cases")}, indent=2))
    return summary
