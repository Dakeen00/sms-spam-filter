"""Threshold sweep and selection. Run on DEV scores only.

A model gives each message a score P(spam). We call it spam when
score >= threshold. A higher threshold flags fewer messages: precision
usually goes up and recall goes down.
"""
import numpy as np

from .config import THRESHOLDS, TARGET_PRECISION
from .metrics import precision_recall_f1


def sweep(scores, y_true, thresholds=THRESHOLDS):
    """Precision, recall and F1 of the spam class at every threshold.

    Returns a list of dicts, one per threshold, in increasing threshold order.
    'n_flagged' is how many messages are predicted spam at that threshold.
    """
    scores = np.asarray(scores, dtype=np.float64)
    rows = []
    for t in thresholds:
        y_pred = (scores >= t).astype(int)
        p, r, f = precision_recall_f1(y_true, y_pred)
        rows.append({"threshold": float(t), "precision": p, "recall": r,
                     "f1": f, "n_flagged": int(y_pred.sum())})
    return rows


def best_f1_threshold(rows):
    """The threshold with the highest F1.

    If several thresholds share the same best F1 (common, because scores
    move in steps), we take the HIGHEST of them: it gives the same F1 but
    flags fewer messages, which is the safer choice for users.
    """
    best = max(r["f1"] for r in rows)
    ties = [r for r in rows if r["f1"] == best]
    return max(ties, key=lambda r: r["threshold"])


def precision_target_threshold(rows, target=TARGET_PRECISION):
    """The LOWEST threshold whose precision is >= target (Stretch goal).

    Lowest, because among all thresholds that reach the target, the lowest
    one catches the most spam (highest recall).

    A threshold that flags no messages at all is NOT counted as reaching the
    target: its precision is undefined (0/0), and a filter that blocks
    nothing is useless.

    Returns a dict:
      {"reached": True,  "row": <the chosen row>}            or
      {"reached": False, "best_precision_row": <row with highest precision>}
    """
    usable = [r for r in rows if r["n_flagged"] > 0]
    meeting = [r for r in usable if r["precision"] >= target]
    if meeting:
        return {"reached": True, "target": target,
                "row": min(meeting, key=lambda r: r["threshold"])}
    if not usable:
        return {"reached": False, "target": target, "best_precision_row": None}
    # Highest precision; among ties, the one with higher recall.
    best = max(usable, key=lambda r: (r["precision"], r["recall"]))
    return {"reached": False, "target": target, "best_precision_row": best}
