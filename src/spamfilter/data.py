"""Load the raw UCI SMS Spam Collection, remove duplicates, and make the
fixed train / dev / test split.

The raw file has one message per line:

    ham<TAB>Go until jurong point, crazy..
    spam<TAB>Free entry in 2 a wkly comp to win FA Cup final tkts ...

We read it, drop exact duplicate messages, then split ONCE with a fixed
seed. The three split files are saved as CSV and never re-made.
"""
import csv
from pathlib import Path

import numpy as np

from .config import LABEL_TO_ID, SPLIT_RATIOS, SPLIT_SEED


# ---------------------------------------------------------------------------
# 1. Reading the raw file
# ---------------------------------------------------------------------------

def read_text_file(path):
    """Read the whole file as text.

    The file should be UTF-8. If it is not, we fall back to Latin-1, which
    can decode any byte, so reading never crashes. We return the text and
    the encoding that worked, so the script can print it.
    """
    raw_bytes = Path(path).read_bytes()
    try:
        return raw_bytes.decode("utf-8-sig"), "utf-8"
    except UnicodeDecodeError:
        return raw_bytes.decode("latin-1"), "latin-1"


def parse_lines(text):
    """Turn the file text into a list of (label, message) pairs.

    - We split each line at the FIRST tab only, so a tab inside the message
      does not break it.
    - Empty lines are skipped.
    - A line with an unknown label (not 'ham' or 'spam') raises an error,
      because silently skipping it would hide a problem in the data.
    """
    rows = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if line.strip() == "":
            continue
        if "\t" not in line:
            raise ValueError(f"Line {line_number} has no tab: {line[:50]!r}")
        label, message = line.split("\t", 1)
        label = label.strip().lower()
        if label not in LABEL_TO_ID:
            raise ValueError(f"Line {line_number} has unknown label {label!r}")
        rows.append((label, message))
    return rows


def load_raw(path):
    """Read and parse the raw dataset file. Returns (rows, encoding)."""
    text, encoding = read_text_file(path)
    return parse_lines(text), encoding


# ---------------------------------------------------------------------------
# 2. Removing duplicates
# ---------------------------------------------------------------------------

def remove_duplicates(rows):
    """Keep only the first copy of every message text.

    Why: the same spam text was often sent to many people. If one copy goes
    to train and another to test, the model is tested on a message it has
    already seen. That makes the test score look better than it really is.

    We also count texts that appear with BOTH labels (once ham, once spam).
    Those are reported, and the first copy is kept like any other duplicate.

    Returns (unique_rows, report) where report is a dict of counts.
    """
    seen = {}            # text -> label of the first copy
    unique_rows = []
    conflicting_texts = set()
    for label, message in rows:
        if message in seen:
            if seen[message] != label:
                conflicting_texts.add(message)
            continue
        seen[message] = label
        unique_rows.append((label, message))

    report = {
        "rows_before": len(rows),
        "rows_after": len(unique_rows),
        "duplicates_removed": len(rows) - len(unique_rows),
        "texts_with_conflicting_labels": len(conflicting_texts),
    }
    return unique_rows, report


# ---------------------------------------------------------------------------
# 3. Stratified split
# ---------------------------------------------------------------------------

def stratified_split(rows, ratios=SPLIT_RATIOS, seed=SPLIT_SEED):
    """Split rows into train, dev and test, keeping the spam share equal.

    How it works:
      1. Put the indexes of ham rows in one list and spam rows in another.
      2. Shuffle each list with the same fixed random seed.
      3. Cut each list into 70% / 15% / 15%.
      4. Join the ham part and spam part of each split, then shuffle the
         split so ham and spam are mixed.

    Because we cut ham and spam separately, each split gets (almost) the
    same percentage of spam as the full data. That is what "stratified"
    means.
    """
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("ratios must add up to 1")

    rng = np.random.default_rng(seed)
    train_idx, dev_idx, test_idx = [], [], []

    for label in sorted(LABEL_TO_ID):          # 'ham' then 'spam', fixed order
        idx = [i for i, (lab, _) in enumerate(rows) if lab == label]
        idx = list(rng.permutation(idx))
        n = len(idx)
        n_train = int(round(n * ratios[0]))
        n_dev = int(round(n * ratios[1]))
        train_idx += idx[:n_train]
        dev_idx += idx[n_train:n_train + n_dev]
        test_idx += idx[n_train + n_dev:]

    splits = {}
    for name, idx in (("train", train_idx), ("dev", dev_idx), ("test", test_idx)):
        idx = list(rng.permutation(idx))
        splits[name] = [rows[int(i)] for i in idx]
    return splits


def split_summary(splits):
    """Count messages and spam share in each split."""
    summary = {}
    for name, rows in splits.items():
        n = len(rows)
        n_spam = sum(1 for label, _ in rows if label == "spam")
        summary[name] = {
            "messages": n,
            "spam": n_spam,
            "ham": n - n_spam,
            "spam_share": round(n_spam / n, 4) if n else 0.0,
        }
    return summary


# ---------------------------------------------------------------------------
# 4. Saving and loading the split files
# ---------------------------------------------------------------------------

def save_split(rows, path):
    """Save rows as a CSV file with columns label,text."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "text"])
        writer.writerows(rows)


def read_split_csv(path):
    """Read a CSV file written by save_split. Returns a list of (label, text)."""
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return [(row["label"], row["text"]) for row in reader]


def load_split(name, splits_dir, allow_test=False):
    """Load one split by name: 'train', 'dev' or 'test'.

    The test split is protected. You must pass allow_test=True to read it.
    Only the final evaluation script does that. This makes it hard to use
    the test set by mistake while tuning.

    Returns (texts, labels) where labels is a NumPy array of 0 (ham) / 1 (spam).
    """
    if name not in ("train", "dev", "test"):
        raise ValueError(f"unknown split {name!r}")
    if name == "test" and not allow_test:
        raise PermissionError(
            "The test split is only for the final evaluation. "
            "Pass allow_test=True only in scripts/07_final_test_evaluation.py."
        )
    rows = read_split_csv(Path(splits_dir) / f"{name}.csv")
    texts = [text for _, text in rows]
    labels = np.array([LABEL_TO_ID[label] for label, _ in rows], dtype=int)
    return texts, labels
