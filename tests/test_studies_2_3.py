"""P5 tests for Studies 2 and 3 (saved outputs only; no retraining, so they run in seconds).

- the rebuilt Study 2 cohort matches the paper's counts
- disagreement rates are recomputed independently from the saved paired predictions
- the comparable set follows the 0.02 rule
- the audit status follows the P3 decision rule
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rashomon import rules  # noqa: E402

DIRS = [ROOT / "outputs/study2", ROOT / "outputs/study2/cvd", ROOT / "outputs/study3"]


def test_study2_cohort_matches_paper():
    d = pd.read_csv(ROOT / "data/study2/0708-0910data.csv", index_col=0)
    d = d[d["RIDAGEYR"] > 40]
    assert len(d) == 7921                                              # paper Table 1
    assert int((d["mortstat"] == 1).sum()) == 1911
    assert int(((d["mortstat"] == 1) & d["ucod_leading"].isin([1, 5])).sum()) == 585
    assert int((d["RIAGENDR"] == 1).sum()) == 3866
    assert round(d["RIDAGEYR"].mean(), 2) == 60.79


@pytest.mark.parametrize("out", DIRS, ids=lambda p: str(p.relative_to(ROOT)))
def test_recompute_disagreement(out):
    s = json.loads((out / "disagreement_summary.json").read_text())
    pred = pd.read_csv(out / "test_predictions.csv")
    S = pred[[f"score::{m}" for m in s["eligible_models"]]].to_numpy()
    assert len(pred) == s["n_test"]
    assert rules.disagreement_rate(S) == pytest.approx(s["label_disagreement_rate"], abs=1e-4)


@pytest.mark.parametrize("out", DIRS, ids=lambda p: str(p.relative_to(ROOT)))
def test_eligible_follows_rule(out):
    s = json.loads((out / "disagreement_summary.json").read_text())
    perf = pd.read_csv(out / "model_performance.csv")
    assert rules.eligible_models(dict(zip(perf["model"], perf["val_auroc"]))) == s["eligible_models"]


def test_status_follows_rule():
    st = pd.read_csv(ROOT / "outputs/reproduction_status.csv").set_index("study_id")
    a2 = pd.read_csv(ROOT / "outputs/study2/reproduction_audit.csv")
    x = a2[a2.main_score].set_index("outcome")
    expect2 = rules.reproduction_status(x["paper"].to_dict(), x["reproduced"].to_dict(), protocol_match=False)
    assert st.loc["study2_bmc_mortality", "status"] == expect2
    a3 = pd.read_csv(ROOT / "outputs/study3/reproduction_audit.csv")
    m = a3[a3.main_score].iloc[0]
    assert st.loc["study3_scirep_uci", "status"] == rules.reproduction_status(
        {"acc": m.paper}, {"acc": m.reproduced}, protocol_match=True)


def test_study3_comparison_uses_real_patients_only():
    s = json.loads((ROOT / "outputs/study3/disagreement_summary.json").read_text())
    real = pd.read_csv(ROOT / "data/study3/[2]combined_statslogExcluded.csv")
    assert s["n_total"] == len(real) == 918
