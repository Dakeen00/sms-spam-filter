"""Step 5: threshold sweep for Naive Bayes and softmax on the DEV split.

For each model: precision / recall / F1 at thresholds 0.01..0.99, the
best-F1 threshold, and (Stretch) the lowest threshold with >= 99% precision.
If no threshold reaches 99% precision, that is recorded honestly together
with the best precision that was reached.

The "deployed" threshold (used by the demo and reported on test):
  the 99%-precision threshold if dev reached it, otherwise the best-F1 one.

Reads : data/splits/dev.csv, models/features.json, naive_bayes.npz, softmax.npz
Writes: results/threshold_sweep_dev.json, results/chosen_thresholds.json,
        results/threshold_curves_dev.png (if matplotlib is installed)
"""
import _common  # noqa: F401

from spamfilter.config import TARGET_PRECISION
from spamfilter.data import load_split
from spamfilter.features import FeaturePipeline
from spamfilter.naive_bayes import MultinomialNaiveBayes
from spamfilter.plots import matplotlib_available, plot_threshold_curves
from spamfilter.softmax import SoftmaxClassifier
from spamfilter.threshold import best_f1_threshold, precision_target_threshold, sweep
from spamfilter.utils import save_json


def dev_scores(paths):
    """P(spam) on dev for both models, using the saved models."""
    dev_texts, y_dev = load_split("dev", paths.splits)
    pipe = FeaturePipeline.load(paths.features)
    nb = MultinomialNaiveBayes.load(paths.nb_model)
    sm = SoftmaxClassifier.load(paths.softmax_model)
    return y_dev, {"naive_bayes": nb.predict_proba_spam(pipe.counts(dev_texts)),
                   "softmax": sm.predict_proba_spam(pipe.tfidf(dev_texts))}


def main(argv=None):
    paths, _ = _common.parse_paths(__doc__, argv=argv)
    y_dev, scores = dev_scores(paths)

    sweep_out, chosen, curves = {}, {}, {}
    for name, s in scores.items():
        rows = sweep(s, y_dev)
        best = best_f1_threshold(rows)
        target = precision_target_threshold(rows, TARGET_PRECISION)
        sweep_out[name] = {"rows": rows, "best_f1": best, "precision_target": target}
        deployed = target["row"] if target["reached"] else best
        chosen[name] = {
            "best_f1_threshold": best["threshold"],
            "precision_target_reached_on_dev": target["reached"],
            "precision_target_threshold": target["row"]["threshold"] if target["reached"] else None,
            "deployed_threshold": deployed["threshold"],
            "deployed_rule": "99% precision on dev" if target["reached"] else "best F1 on dev (99% precision not reached)",
        }
        curves[name] = {"rows": rows, "best_f1": best,
                        "target": target["row"] if target["reached"] else None}
        print(f"{name}: best F1 {best['f1']:.4f} at t={best['threshold']:.2f} "
              f"(P {best['precision']:.4f}, R {best['recall']:.4f})")
        if target["reached"]:
            r = target["row"]
            print(f"  99% precision reached at t={r['threshold']:.2f}: P {r['precision']:.4f}, R {r['recall']:.4f}")
        else:
            r = target["best_precision_row"]
            print("  99% precision NOT reached on dev." +
                  (f" Best precision {r['precision']:.4f} at t={r['threshold']:.2f} (R {r['recall']:.4f})" if r else ""))

    save_json(sweep_out, paths.results / "threshold_sweep_dev.json")
    save_json(chosen, paths.thresholds)
    print("Wrote results/threshold_sweep_dev.json and results/chosen_thresholds.json")
    if matplotlib_available():
        plot_threshold_curves(curves, paths.results / "threshold_curves_dev.png")
        print("Wrote results/threshold_curves_dev.png")
    else:
        print("matplotlib not installed: threshold plot skipped")


if __name__ == "__main__":
    main()
