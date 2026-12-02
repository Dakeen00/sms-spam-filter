"""Evaluation metrics, written by us with NumPy.

We wrote the metrics ourselves because they are short and easy to explain. tests/test_metrics.py cross-checks our
numbers against sklearn.metrics when scikit-learn is installed.

Spam (1) is the positive class.
                     predicted ham   predicted spam
    true ham   (0)        TN              FP
    true spam  (1)        FN              TP
"""
import numpy as np


def confusion_matrix(y_true, y_pred):
    """2x2 matrix [[TN, FP], [FN, TP]]. Rows = true label, columns = predicted."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def _safe_divide(a, b):
    """a / b, but 0.0 when b is 0 (e.g. precision when nothing is predicted spam)."""
    return float(a) / float(b) if b else 0.0


def precision_recall_f1(y_true, y_pred, positive=1):
    """Precision, recall and F1 for one class (default: spam).

        precision = TP / (TP + FP)   "of the messages we flagged, how many were right"
        recall    = TP / (TP + FN)   "of the real spam, how much did we catch"
        F1        = 2 * P * R / (P + R)
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(np.sum((y_pred == positive) & (y_true == positive)))
    fp = int(np.sum((y_pred == positive) & (y_true != positive)))
    fn = int(np.sum((y_pred != positive) & (y_true == positive)))
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    f1 = _safe_divide(2 * precision * recall, precision + recall)
    return precision, recall, f1


def accuracy(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred)) if len(y_true) else 0.0


def evaluate(y_true, y_pred):
    """All the numbers we report for one model on one split, as a dict."""
    p_spam, r_spam, f_spam = precision_recall_f1(y_true, y_pred, positive=1)
    p_ham, r_ham, f_ham = precision_recall_f1(y_true, y_pred, positive=0)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": accuracy(y_true, y_pred),
        "spam_precision": p_spam,
        "spam_recall": r_spam,
        "spam_f1": f_spam,
        "ham_precision": p_ham,
        "ham_recall": r_ham,
        "ham_f1": f_ham,
        "macro_f1": (f_spam + f_ham) / 2,     # plain average of the two F1s
        "confusion_matrix": cm.tolist(),      # [[TN, FP], [FN, TP]]
        "n_messages": int(len(y_true)),
    }
