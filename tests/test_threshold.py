"""Threshold tests on synthetic scores where the answers are known in advance.

scores = [0.9, 0.8, 0.7, 0.4, 0.3, 0.2]
labels = [1,   1,   0,   1,   0,   0  ]
Rule: spam if score >= t.
  t in 0.71..0.80 : flags 0.9, 0.8          TP 2 FP 0 FN 1 -> P 1.00 R 0.667 F1 0.800
  t in 0.41..0.70 : flags 0.9, 0.8, 0.7     TP 2 FP 1 FN 1 -> P 0.667 R 0.667 F1 0.667
  t in 0.31..0.40 : flags 4 messages        TP 3 FP 1 FN 0 -> P 0.75 R 1.00  F1 0.857  <- best F1
  t in 0.21..0.30 : flags 5                 TP 3 FP 2      -> P 0.60 R 1.00  F1 0.75
Best F1 = 0.857 for t = 0.31 .. 0.40 -> we pick the highest tie: 0.40
99% precision: reached for t = 0.71 .. 0.90 -> we pick the lowest: 0.71 (recall 0.667)
"""
import pytest

from spamfilter.threshold import best_f1_threshold, precision_target_threshold, sweep

SCORES = [0.9, 0.8, 0.7, 0.4, 0.3, 0.2]
LABELS = [1, 1, 0, 1, 0, 0]


def test_sweep_values():
    rows = {r["threshold"]: r for r in sweep(SCORES, LABELS)}
    assert rows[0.75]["precision"] == 1.0 and rows[0.75]["recall"] == pytest.approx(2 / 3)
    assert rows[0.5]["f1"] == pytest.approx(2 / 3)
    assert rows[0.35]["f1"] == pytest.approx(6 / 7)
    assert rows[0.95]["n_flagged"] == 0


def test_best_f1_threshold():
    best = best_f1_threshold(sweep(SCORES, LABELS))
    assert best["threshold"] == 0.40
    assert best["f1"] == pytest.approx(6 / 7)


def test_precision_target_reached():
    out = precision_target_threshold(sweep(SCORES, LABELS), target=0.99)
    assert out["reached"] is True
    assert out["row"]["threshold"] == 0.71
    assert out["row"]["recall"] == pytest.approx(2 / 3)


def test_precision_target_not_reached_is_reported_honestly():
    # The highest score is ham, so no threshold reaches 99% precision.
    scores = [0.95, 0.8, 0.6, 0.3]
    labels = [0, 1, 1, 0]
    out = precision_target_threshold(sweep(scores, labels), target=0.99)
    assert out["reached"] is False
    # Best precision is 2/3 (flag 0.95, 0.8, 0.6) for t = 0.31 .. 0.60
    assert out["best_precision_row"]["precision"] == pytest.approx(2 / 3)


def test_flagging_nothing_does_not_count_as_99_percent():
    out = precision_target_threshold(sweep([0.1, 0.2], [1, 0]), target=0.99)
    assert out["reached"] is False
