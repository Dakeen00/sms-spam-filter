"""Explainable demo: type a message, see what both models think and why.

For every message it prints:
  - the tokens our tokenizer produced, and which ones are unknown to the vocabulary
  - P(spam) from Naive Bayes and from the softmax classifier (real model output)
  - the verdict of each model at its deployed threshold (chosen on dev)
  - the 5 words that pushed each model most towards spam, with their real
    contribution to the model's score

Run (after scripts 01-05):
    python demo/app.py                       interactive loop, empty line to quit
    python demo/app.py --message "WIN cash"  one message
    python demo/app.py --file demo/demo_messages.txt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spamfilter.config import Paths  # noqa: E402
from spamfilter.features import FeaturePipeline  # noqa: E402
from spamfilter.naive_bayes import MultinomialNaiveBayes  # noqa: E402
from spamfilter.softmax import SoftmaxClassifier  # noqa: E402
from spamfilter.tokenizer import tokenize  # noqa: E402
from spamfilter.utils import load_json  # noqa: E402


class Demo:
    def __init__(self, paths):
        self.pipe = FeaturePipeline.load(paths.features)
        self.nb = MultinomialNaiveBayes.load(paths.nb_model)
        self.sm = SoftmaxClassifier.load(paths.softmax_model)
        chosen = load_json(paths.thresholds)
        self.t_nb = chosen["naive_bayes"]["deployed_threshold"]
        self.t_sm = chosen["softmax"]["deployed_threshold"]

    def analyse(self, message):
        """Return a dict with everything the demo prints (used by the tests too)."""
        tokens = tokenize(message)
        counts = self.pipe.counts([message])
        tfidf = self.pipe.tfidf([message])
        p_nb = float(self.nb.predict_proba_spam(counts)[0])
        p_sm = float(self.sm.predict_proba_spam(tfidf)[0])
        return {
            "tokens": tokens,
            "unknown_tokens": [t for t in tokens if t not in self.pipe.vocab],
            "nb_p_spam": p_nb, "nb_threshold": self.t_nb, "nb_is_spam": p_nb >= self.t_nb,
            "nb_top_words": self.nb.explain(counts[0], self.pipe.vocab, k=5),
            "sm_p_spam": p_sm, "sm_threshold": self.t_sm, "sm_is_spam": p_sm >= self.t_sm,
            "sm_top_words": self.sm.explain(tfidf[0], self.pipe.vocab, k=5),
        }

    def show(self, message):
        r = self.analyse(message)
        print("-" * 70)
        print(f"Message : {message}")
        print(f"Tokens  : {r['tokens']}")
        print(f"Unknown : {r['unknown_tokens'] or 'none'}  (ignored by both models)")
        for tag, name in (("nb", "Naive Bayes"), ("sm", "Softmax    ")):
            verdict = "SPAM" if r[f"{tag}_is_spam"] else "ham"
            print(f"{name}: P(spam) = {r[f'{tag}_p_spam']:.4f}  threshold {r[f'{tag}_threshold']:.2f}"
                  f"  ->  {verdict}")
        print("  Naive Bayes, words pushing towards spam (count, log-ratio contribution):")
        for tok, c, contrib in r["nb_top_words"]:
            print(f"      {tok:15s} x{c}  {contrib:+.3f}")
        print("  Softmax, words pushing towards spam (tf-idf * weight difference):")
        for tok, contrib in r["sm_top_words"]:
            print(f"      {tok:15s}     {contrib:+.3f}")
        print("  (a negative number means the word actually pushed towards ham)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--message")
    parser.add_argument("--file", help="text file, one message per line")
    parser.add_argument("--root", default=None)
    args = parser.parse_args(argv)
    demo = Demo(Paths(args.root) if args.root else Paths())
    if args.message:
        demo.show(args.message)
    elif args.file:
        for line in Path(args.file).read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                demo.show(line.strip())
    else:
        print("Type a message and press Enter (empty line to quit).")
        while True:
            try:
                message = input("> ").strip()
            except EOFError:
                break
            if not message:
                break
            demo.show(message)


if __name__ == "__main__":
    main()
