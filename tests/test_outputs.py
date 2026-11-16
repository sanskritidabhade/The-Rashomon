"""Regression tests on saved outputs (checks E2, E3, E5 / NFR4).

- every model shown together uses the same features and held-out rows
- the disagreement rate is recomputed independently from saved test predictions
- for every synthetic profile, re-scoring with the saved models gives the same
  numbers and the same warning as the stored file the app displays
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rashomon import rules  # noqa: E402
from rashomon.profiles import load_models, score_profiles  # noqa: E402

OUT = ROOT / "outputs" / "study1"


@pytest.fixture(scope="module")
def summary():
    # saved models only load on the setup that built them -> rebuild once if needed
    from rashomon.build import build_all, models_ok
    if not models_ok():
        build_all(verbose=False)
    return json.loads((OUT / "disagreement_summary.json").read_text())


def test_recompute_disagreement_rate(summary):
    pred = pd.read_csv(OUT / "test_predictions.csv")
    S = pred[[f"score::{m}" for m in summary["eligible_models"]]].to_numpy()
    assert rules.disagreement_rate(S) == pytest.approx(summary["label_disagreement_rate"], abs=1e-4)
    assert len(pred) == summary["n_test"]


def test_test_rows_not_in_training(summary):
    from rashomon.comparison import load_study1, split
    df, _ = load_study1(ROOT / "data" / "study1")
    tr, va, te = split(df)
    assert not (set(tr) & set(te)) and not (set(va) & set(te)) and not (set(tr) & set(va))


def test_all_models_share_features(summary):
    models = load_models(ROOT / "models" / "study1")
    feats = {tuple(models[m]["features"]) for m in summary["eligible_models"]}
    assert len(feats) == 1 and list(feats.pop()) == summary["features"]


def test_eligible_set_follows_rule(summary):
    perf = pd.read_csv(OUT / "model_performance.csv")
    expected = rules.eligible_models(dict(zip(perf["model"], perf["val_auroc"])))
    assert expected == summary["eligible_models"]


def test_app_numbers_match_saved_models(summary):
    prof = pd.read_csv(OUT / "synthetic_profiles.csv")
    stored = pd.read_csv(OUT / "synthetic_predictions.csv")
    assert prof["profile_id"].nunique() >= 10                      # E5: at least 10 examples
    fresh = score_profiles(prof, load_models(ROOT / "models" / "study1"), summary)
    m = stored.merge(fresh, on=["profile_id", "model"], suffixes=("_s", "_f"))
    assert len(m) == len(stored)
    assert np.allclose(m["calibrated_prob_s"], m["calibrated_prob_f"], atol=1e-4)
    assert (m["label_at_0.5_s"] == m["label_at_0.5_f"]).all()
    assert (m["warning_s"] == m["warning_f"]).all()
