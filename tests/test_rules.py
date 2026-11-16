"""Unit tests for the P3 decision rules (checks E2, E3, E4)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rashomon import rules  # noqa: E402

OK = {"A": True, "B": True}


# ---------- E3: disagreement calculation on hand-built cases ----------
def test_identical_labels_no_warning():
    d = rules.case_decision({"A": 0.7, "B": 0.8}, {"A": 0.30, "B": 0.35}, True, OK)
    assert d["label_split"] is False and d["warning"] is False
    assert d["consensus"] == pytest.approx(0.325)


def test_opposite_labels_warn():
    d = rules.case_decision({"A": 0.4, "B": 0.6}, {"A": 0.20, "B": 0.25}, True, OK)
    assert d["label_split"] is True and d["warning"] is True
    assert "opposite sides" in d["reason"]


def test_spread_exactly_020_warns():
    d = rules.case_decision({"A": 0.1, "B": 0.2}, {"A": 0.10, "B": 0.30}, True, OK)
    assert d["spread"] == pytest.approx(0.20)
    assert d["warning"] is True


def test_spread_just_below_020_no_warning():
    d = rules.case_decision({"A": 0.1, "B": 0.2}, {"A": 0.10, "B": 0.299}, True, OK)
    assert d["warning"] is False


def test_cutoff_is_inclusive_at_050():
    assert rules.labels_from_scores([0.5, 0.4999]).tolist() == [1, 0]


def test_disagreement_rate():
    S = np.array([[0.1, 0.2], [0.6, 0.4], [0.7, 0.9], [0.3, 0.8]])
    assert rules.disagreement_rate(S) == pytest.approx(0.5)


# ---------- E4: consensus safeguard ----------
def test_no_mean_for_different_outcomes():          # E2 as well
    d = rules.case_decision({"A": 0.4, "B": 0.6}, {"A": 0.3, "B": 0.5}, same_target=False,
                            calibration_ok=OK)
    assert d["consensus"] is None and "different outcomes" in d["reason"]


def test_no_mean_with_one_model():
    d = rules.case_decision({"A": 0.4}, {"A": 0.3}, True, {"A": True})
    assert d["consensus"] is None


def test_no_mean_when_calibration_fails():
    d = rules.case_decision({"A": 0.4, "B": 0.45}, {"A": 0.3, "B": 0.32}, True,
                            {"A": True, "B": False})
    assert d["consensus"] is None and "calibration" in d["reason"]


# ---------- eligibility + reproduction status ----------
def test_eligible_within_002():
    assert rules.eligible_models({"a": 0.80, "b": 0.781, "c": 0.779}) == ["a", "b"]


def test_reproduction_status_rules():
    rep = {"acc": 0.82, "auc": 0.81}
    assert rules.reproduction_status(rep, {"acc": 0.83, "auc": 0.80}) == "Fully reproduced"
    assert rules.reproduction_status(rep, {"acc": 0.70, "auc": 0.80}) == "Partially reproduced"
    assert rules.reproduction_status(rep, {"acc": 0.83, "auc": 0.80},
                                     protocol_match=False) == "Partially reproduced"
    assert rules.reproduction_status(rep, {"acc": 0.70, "auc": 0.70}) == "Not reproduced"
    assert rules.reproduction_status(rep, {}) == "Not reproduced"


def test_ece_perfect_and_bad():
    y = np.array([0, 0, 1, 1])
    assert rules.expected_calibration_error(y, [0.0, 0.0, 1.0, 1.0]) == pytest.approx(0)
    assert rules.expected_calibration_error(y, [1.0, 1.0, 0.0, 0.0]) == pytest.approx(1)
