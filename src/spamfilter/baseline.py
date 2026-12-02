"""Baseline: always predict ham (not spam).

This model learns nothing. It shows the "accuracy trap": because about 87%
of messages are ham, it gets about 87% accuracy while catching zero spam.
"""
import numpy as np

from .config import HAM


class AlwaysHamClassifier:
    def fit(self, X=None, y=None):
        return self                      # nothing to learn

    def predict_proba_spam(self, n_messages):
        """P(spam) for each message: always 0."""
        return np.zeros(n_messages, dtype=np.float64)

    def predict(self, n_messages):
        """Label for each message: always ham (0)."""
        return np.full(n_messages, HAM, dtype=int)
