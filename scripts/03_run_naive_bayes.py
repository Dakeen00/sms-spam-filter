"""Step 3: Multinomial Naive Bayes on bag-of-words counts.

Fits the feature pipeline (vocabulary + IDF) on TRAIN only and saves it,
so script 04 and the demo use exactly the same vocabulary.
Tries every alpha in config.NB_ALPHAS, picks the one with the best
spam F1 on DEV (threshold 0.5), and saves that model.

Reads : data/splits/train.csv, dev.csv
Writes: models/features.json, models/naive_bayes.npz
        results/naive_bayes_dev.json, results/nb_top_words.json
"""
import _common  # noqa: F401

from spamfilter.config import NB_ALPHAS
from spamfilter.data import load_split
from spamfilter.features import FeaturePipeline
from spamfilter.metrics import evaluate
from spamfilter.naive_bayes import MultinomialNaiveBayes
from spamfilter.utils import save_json


def main(argv=None):
    paths, _ = _common.parse_paths(__doc__, argv=argv)
    train_texts, y_train = load_split("train", paths.splits)
    dev_texts, y_dev = load_split("dev", paths.splits)

    pipe = FeaturePipeline().fit(train_texts)           # TRAIN ONLY
    paths.models.mkdir(parents=True, exist_ok=True)
    pipe.save(paths.features)
    print(f"Vocabulary size (train, min count {pipe.min_count}): {len(pipe.vocab)}")

    X_train = pipe.counts(train_texts)
    X_dev = pipe.counts(dev_texts)

    tried = []
    for alpha in NB_ALPHAS:
        model = MultinomialNaiveBayes(alpha=alpha).fit(X_train, y_train)
        m = evaluate(y_dev, model.predict(X_dev))
        tried.append({"alpha": alpha, "dev_metrics": m})
        print(f"  alpha={alpha:<4}: dev spam P {m['spam_precision']:.4f} "
              f"R {m['spam_recall']:.4f} F1 {m['spam_f1']:.4f}")

    # Best spam F1; if tied, the larger alpha (more smoothing = simpler model).
    best = max(tried, key=lambda r: (r["dev_metrics"]["spam_f1"], r["alpha"]))
    model = MultinomialNaiveBayes(alpha=best["alpha"]).fit(X_train, y_train)
    model.save(paths.nb_model)

    spam_words, ham_words = model.top_words(pipe.vocab, k=15)
    save_json({"note": "log P(w|spam) - log P(w|ham), from the chosen NB model",
               "top_spam_words": spam_words, "top_ham_words": ham_words},
              paths.results / "nb_top_words.json")
    save_json({"model": "multinomial_naive_bayes", "split": "dev",
               "vocab_size": len(pipe.vocab), "tried": tried,
               "chosen_alpha": best["alpha"], "chosen_dev_metrics": best["dev_metrics"]},
              paths.results / "naive_bayes_dev.json")
    print(f"Chosen alpha = {best['alpha']}. Wrote models/naive_bayes.npz, "
          "results/naive_bayes_dev.json, results/nb_top_words.json")


if __name__ == "__main__":
    main()
