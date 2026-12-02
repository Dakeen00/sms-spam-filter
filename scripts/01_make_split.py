"""Step 1: read the raw file, remove duplicates, make the fixed split.

Reads : data/raw/SMSSpamCollection
Writes: data/splits/train.csv, dev.csv, test.csv
        results/split_summary.json
        results/manual_inspection.txt  (10 spam + 10 ham TRAIN messages to read by hand)

The split is made ONCE. If the split files already exist, the script stops,
unless you pass --force (only do that if you really mean to re-split, and
never after you have looked at test results).
"""
import _common  # noqa: F401  (sets up the import path)

import numpy as np

from spamfilter.config import SPLIT_RATIOS, SPLIT_SEED
from spamfilter.data import (load_raw, remove_duplicates, save_split,
                             split_summary, stratified_split)
from spamfilter.utils import save_json


def main(argv=None):
    paths, args = _common.parse_paths(
        __doc__, [("--force", {"action": "store_true",
                               "help": "overwrite existing split files"})], argv)

    if (paths.splits / "train.csv").exists() and not args.force:
        print(f"Split files already exist in {paths.splits}. The split is fixed; "
              "not re-making it. Use --force only if you really mean it.")
        return

    rows, encoding = load_raw(paths.raw)
    print(f"Read {len(rows)} messages from {paths.raw} (encoding: {encoding})")

    unique_rows, dedup = remove_duplicates(rows)
    print(f"Removed {dedup['duplicates_removed']} exact duplicates -> {dedup['rows_after']} messages")
    print(f"Texts that appeared with both labels: {dedup['texts_with_conflicting_labels']}")

    n_spam_all = sum(1 for lab, _ in rows if lab == "spam")
    n_spam_unique = sum(1 for lab, _ in unique_rows if lab == "spam")

    splits = stratified_split(unique_rows, SPLIT_RATIOS, SPLIT_SEED)
    for name, split_rows in splits.items():
        save_split(split_rows, paths.splits / f"{name}.csv")

    summary = {
        "raw_file": str(paths.raw.name),
        "encoding": encoding,
        "before_dedup": {"messages": len(rows), "spam": n_spam_all,
                         "spam_share": round(n_spam_all / len(rows), 4)},
        "dedup": dedup,
        "after_dedup": {"messages": len(unique_rows), "spam": n_spam_unique,
                        "spam_share": round(n_spam_unique / len(unique_rows), 4)},
        "seed": SPLIT_SEED,
        "ratios": list(SPLIT_RATIOS),
        "splits": split_summary(splits),
    }
    save_json(summary, paths.results / "split_summary.json")
    for name, s in summary["splits"].items():
        print(f"  {name:5s}: {s['messages']:5d} messages, {s['spam']:4d} spam ({s['spam_share']:.2%})")

    # 20 TRAIN messages to read by hand (never dev/test, to avoid peeking).
    rng = np.random.default_rng(SPLIT_SEED)
    lines = ["20 TRAIN messages picked at random (seed 42) to read by hand.",
             "Write your notes about patterns (prizes, phone numbers, URLs, caps, short codes) below.", ""]
    for label in ("spam", "ham"):
        pool = [text for lab, text in splits["train"] if lab == label]
        for i in rng.choice(len(pool), size=min(10, len(pool)), replace=False):
            lines.append(f"[{label}] {pool[int(i)]}")
        lines.append("")
    (paths.results / "manual_inspection.txt").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote results/split_summary.json and results/manual_inspection.txt")


if __name__ == "__main__":
    main()
