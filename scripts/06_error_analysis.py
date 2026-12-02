"""Step 6: collect the real mistakes on the DEV split for error analysis.

For each model, at its deployed threshold, every false positive and false
negative is saved with its text, its score, the number of tokens and how
many of them are unknown to the vocabulary (out-of-vocabulary). You then
read the CSV, pick 15-20 mistakes and group them by hand for the report.

Reads : data/splits/dev.csv, models/*, results/chosen_thresholds.json
Writes: results/errors_dev_naive_bayes.csv, results/errors_dev_softmax.csv,
        results/errors_dev_summary.json
"""
import _common  # noqa: F401

from spamfilter.data import load_split
from spamfilter.errors import collect_errors, save_errors_csv
from spamfilter.features import FeaturePipeline
from spamfilter.naive_bayes import MultinomialNaiveBayes
from spamfilter.softmax import SoftmaxClassifier
from spamfilter.tokenizer import tokenize
from spamfilter.utils import load_json, save_json


def main(argv=None):
    paths, _ = _common.parse_paths(__doc__, argv=argv)
    dev_texts, y_dev = load_split("dev", paths.splits)
    pipe = FeaturePipeline.load(paths.features)
    chosen = load_json(paths.thresholds)
    scores = {
        "naive_bayes": MultinomialNaiveBayes.load(paths.nb_model).predict_proba_spam(pipe.counts(dev_texts)),
        "softmax": SoftmaxClassifier.load(paths.softmax_model).predict_proba_spam(pipe.tfidf(dev_texts)),
    }
    summary = {}
    for name, s in scores.items():
        t = chosen[name]["deployed_threshold"]
        errors = collect_errors(dev_texts, y_dev, s, t)
        for e in errors:
            toks = tokenize(e["text"])
            e["n_tokens"] = len(toks)
            e["n_oov_tokens"] = sum(1 for tok in toks if tok not in pipe.vocab)
        save_errors_csv(errors, paths.results / f"errors_dev_{name}.csv",
                        extra_fields=["n_tokens", "n_oov_tokens"])
        n_fp = sum(1 for e in errors if e["type"] == "false_positive")
        summary[name] = {"threshold": t, "false_positives": n_fp,
                         "false_negatives": len(errors) - n_fp}
        print(f"{name} @ t={t:.2f}: {n_fp} false positives, {len(errors) - n_fp} false negatives")
    save_json(summary, paths.results / "errors_dev_summary.json")
    print("Wrote results/errors_dev_*.csv and results/errors_dev_summary.json")


if __name__ == "__main__":
    main()
