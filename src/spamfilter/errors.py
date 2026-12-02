"""Collect the real mistakes of a model for error analysis."""
import csv
from pathlib import Path

import numpy as np

from .config import ID_TO_LABEL


def collect_errors(texts, y_true, scores, threshold):
    """Every false positive (ham flagged as spam) and false negative
    (spam that got through), with its text and score.

    Sorted so the most confident mistakes come first:
      false positives by highest score, false negatives by lowest score.
    """
    scores = np.asarray(scores, dtype=np.float64)
    y_true = np.asarray(y_true).astype(int)
    y_pred = (scores >= threshold).astype(int)
    errors = []
    for i in np.nonzero(y_pred != y_true)[0]:
        kind = "false_positive" if y_pred[i] == 1 else "false_negative"
        errors.append({"index": int(i), "type": kind,
                       "true_label": ID_TO_LABEL[int(y_true[i])],
                       "score_spam": float(scores[i]), "text": texts[i]})
    fps = sorted([e for e in errors if e["type"] == "false_positive"],
                 key=lambda e: -e["score_spam"])
    fns = sorted([e for e in errors if e["type"] == "false_negative"],
                 key=lambda e: e["score_spam"])
    return fps + fns


def save_errors_csv(errors, path, extra_fields=()):
    """Write the errors to a CSV file. extra_fields are added before 'text'."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["index", "type", "true_label", "score_spam", *extra_fields, "text"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for e in errors:
            writer.writerow({**e, "score_spam": f"{e['score_spam']:.6f}"})
