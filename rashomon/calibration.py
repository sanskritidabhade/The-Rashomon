"""Platt scaling fitted on validation rows only (never test rows)."""
import numpy as np
from sklearn.linear_model import LogisticRegression


class PlattCalibrator:
    """Maps a model's raw score to a calibrated probability. Fitted on VALIDATION rows only."""

    def fit(self, scores, y):
        x = self._logit(scores).reshape(-1, 1)
        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(x, y)
        return self

    def predict(self, scores):
        return self.lr.predict_proba(self._logit(scores).reshape(-1, 1))[:, 1]

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
