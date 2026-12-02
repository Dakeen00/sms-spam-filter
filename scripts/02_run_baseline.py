"""Step 2: the always-ham baseline on the DEV split.

Reads : data/splits/dev.csv
Writes: results/baseline_dev.json
"""
import _common  # noqa: F401

from spamfilter.baseline import AlwaysHamClassifier
from spamfilter.data import load_split
from spamfilter.metrics import evaluate
from spamfilter.utils import save_json


def main(argv=None):
    paths, _ = _common.parse_paths(__doc__, argv=argv)
    dev_texts, y_dev = load_split("dev", paths.splits)
    model = AlwaysHamClassifier().fit()
    result = evaluate(y_dev, model.predict(len(dev_texts)))
    save_json({"model": "always_ham", "split": "dev", "metrics": result},
              paths.results / "baseline_dev.json")
    print(f"Baseline on dev: accuracy {result['accuracy']:.4f}, "
          f"spam recall {result['spam_recall']:.4f}, spam F1 {result['spam_f1']:.4f}")
    print("Wrote results/baseline_dev.json")


if __name__ == "__main__":
    main()
