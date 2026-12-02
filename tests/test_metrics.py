"""Metric tests, hand-computed.

y_true = [1, 1, 0, 0, 1, 0]
y_pred = [1, 0, 0, 1, 1, 0]
TP = 2 (positions 0, 4), FN = 1 (pos 1), FP = 1 (pos 3), TN = 2 (pos 2, 5)
spam: precision 2/3, recall 2/3, F1 2/3
ham : precision 2/3, recall 2/3, F1 2/3   -> macro-F1 2/3, accuracy 4/6
"""
import numpy as np
import pytest

from spamfilter.metrics import accuracy, confusion_matrix, evaluate, precision_recall_f1

Y_TRUE = [1, 1, 0, 0, 1, 0]
Y_PRED = [1, 0, 0, 1, 1, 0]


def test_confusion_matrix():
    assert confusion_matrix(Y_TRUE, Y_PRED).tolist() == [[2, 1], [1, 2]]   # [[TN, FP], [FN, TP]]


def test_precision_recall_f1():
    assert precision_recall_f1(Y_TRUE, Y_PRED) == pytest.approx((2 / 3, 2 / 3, 2 / 3))


def test_unbalanced_example():
    # TP=1, FP=0, FN=2 -> P = 1, R = 1/3, F1 = 2*1*(1/3)/(4/3) = 0.5
    assert precision_recall_f1([1, 1, 1, 0], [1, 0, 0, 0]) == pytest.approx((1.0, 1 / 3, 0.5))


def test_no_positive_predictions_gives_zero_not_crash():
    assert precision_recall_f1([1, 0], [0, 0]) == (0.0, 0.0, 0.0)


def test_evaluate():
    m = evaluate(Y_TRUE, Y_PRED)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["macro_f1"] == pytest.approx(2 / 3)
    assert m["confusion_matrix"] == [[2, 1], [1, 2]]
    assert accuracy([], []) == 0.0


def test_cross_check_with_sklearn():
    skm = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    yt = rng.integers(0, 2, 50); yp = rng.integers(0, 2, 50)
    m = evaluate(yt, yp)
    assert m["spam_precision"] == pytest.approx(skm.precision_score(yt, yp))
    assert m["spam_recall"] == pytest.approx(skm.recall_score(yt, yp))
    assert m["spam_f1"] == pytest.approx(skm.f1_score(yt, yp))
    assert m["macro_f1"] == pytest.approx(skm.f1_score(yt, yp, average="macro"))
    assert m["confusion_matrix"] == skm.confusion_matrix(yt, yp).tolist()
