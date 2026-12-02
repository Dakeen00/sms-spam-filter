"""Stretch: how much does recall drop when spam words are disguised?

We take the spam messages of the DEV split and rewrite every word with a
fixed rule (o->0, e->3, i->1, a->4, s->5), like "free prize" -> "fr33 pr1z3".
Then we measure spam recall on the original and on the disguised messages,
with each model's deployed threshold. Uses dev only, never test.

Reads : data/splits/dev.csv, models/*, results/chosen_thresholds.json
Writes: results/stretch_obfuscation_dev.json
"""
import _common  # noqa: F401

import numpy as np

from spamfilter.data import load_split
from spamfilter.features import FeaturePipeline
from spamfilter.naive_bayes import MultinomialNaiveBayes
from spamfilter.softmax import SoftmaxClassifier
from spamfilter.utils import load_json, save_json

LEET = str.maketrans({"o": "0", "e": "3", "i": "1", "a": "4", "s": "5",
                      "O": "0", "E": "3", "I": "1", "A": "4", "S": "5"})


def obfuscate(text):
    return text.translate(LEET)


def main(argv=None):
    paths, _ = _common.parse_paths(__doc__, argv=argv)
    dev_texts, y_dev = load_split("dev", paths.splits)
    spam = [t for t, y in zip(dev_texts, y_dev) if y == 1]
    disguised = [obfuscate(t) for t in spam]
    pipe = FeaturePipeline.load(paths.features)
    chosen = load_json(paths.thresholds)
    models = {"naive_bayes": (MultinomialNaiveBayes.load(paths.nb_model), pipe.counts),
              "softmax": (SoftmaxClassifier.load(paths.softmax_model), pipe.tfidf)}
    out = {"n_spam_messages": len(spam), "examples": [
        {"original": a, "disguised": b} for a, b in zip(spam[:5], disguised[:5])]}
    for name, (model, featurize) in models.items():
        t = chosen[name]["deployed_threshold"]
        r_orig = float(np.mean(model.predict_proba_spam(featurize(spam)) >= t))
        r_disg = float(np.mean(model.predict_proba_spam(featurize(disguised)) >= t))
        out[name] = {"threshold": t, "recall_original": r_orig, "recall_disguised": r_disg}
        print(f"{name} @ t={t:.2f}: spam recall {r_orig:.4f} -> {r_disg:.4f} after disguising")
    save_json(out, paths.results / "stretch_obfuscation_dev.json")
    print("Wrote results/stretch_obfuscation_dev.json")


if __name__ == "__main__":
    main()
