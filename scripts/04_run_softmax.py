"""Step 4: softmax classifier on TF-IDF vectors.

Uses the feature pipeline saved by script 03 (vocabulary + IDF from TRAIN).
Tries every (learning rate, weight decay) pair from config.py. Each run uses
early stopping on DEV spam F1. The best run (highest dev spam F1, then
lowest dev loss) is saved.

Reads : data/splits/train.csv, dev.csv, models/features.json
Writes: models/softmax.npz, results/softmax_dev.json,
        results/softmax_learning_curve.png (if matplotlib is installed)
"""
import _common  # noqa: F401

from spamfilter import config
from spamfilter.data import load_split
from spamfilter.features import FeaturePipeline
from spamfilter.metrics import evaluate
from spamfilter.plots import matplotlib_available, plot_learning_curve
from spamfilter.softmax import SoftmaxClassifier
from spamfilter.utils import save_json


def main(argv=None):
    paths, _ = _common.parse_paths(__doc__, argv=argv)
    train_texts, y_train = load_split("train", paths.splits)
    dev_texts, y_dev = load_split("dev", paths.splits)
    pipe = FeaturePipeline.load(paths.features)
    X_train = pipe.tfidf(train_texts)
    X_dev = pipe.tfidf(dev_texts)

    runs = []
    best_model, best_key = None, None
    for lr in config.SOFTMAX_LEARNING_RATES:
        for wd in config.SOFTMAX_WEIGHT_DECAYS:
            model = SoftmaxClassifier(X_train.shape[1], learning_rate=lr,
                                      weight_decay=wd, seed=config.SOFTMAX_SEED)
            model.fit(X_train, y_train, X_dev, y_dev,
                      epochs=config.SOFTMAX_MAX_EPOCHS,
                      batch_size=config.SOFTMAX_BATCH_SIZE,
                      patience=config.SOFTMAX_PATIENCE)
            m = evaluate(y_dev, model.predict(X_dev))
            dev_loss = model.loss(X_dev, y_dev)
            runs.append({"learning_rate": lr, "weight_decay": wd,
                         "best_epoch": model.best_epoch,
                         "epochs_run": len(model.history),
                         "dev_loss_at_best_epoch": dev_loss, "dev_metrics": m})
            print(f"  lr={lr:<4} wd={wd:<7}: best epoch {model.best_epoch:3d}/{len(model.history):3d}, "
                  f"dev spam F1 {m['spam_f1']:.4f}, dev loss {dev_loss:.4f}")
            key = (m["spam_f1"], -dev_loss)
            if best_key is None or key > best_key:
                best_key, best_model = key, model
                best_run = runs[-1]

    best_model.save(paths.softmax_model)
    save_json({"model": "softmax_tfidf", "split": "dev",
               "batch_size": config.SOFTMAX_BATCH_SIZE,
               "max_epochs": config.SOFTMAX_MAX_EPOCHS,
               "patience": config.SOFTMAX_PATIENCE, "runs": runs,
               "chosen": best_run, "chosen_history": best_model.history},
              paths.results / "softmax_dev.json")
    print(f"Chosen: lr={best_run['learning_rate']}, wd={best_run['weight_decay']}, "
          f"epoch {best_run['best_epoch']}. Wrote models/softmax.npz, results/softmax_dev.json")

    if matplotlib_available():
        plot_learning_curve(best_model.history, paths.results / "softmax_learning_curve.png",
                            title=f"Softmax (lr={best_run['learning_rate']}, wd={best_run['weight_decay']})")
        print("Wrote results/softmax_learning_curve.png")
    else:
        print("matplotlib not installed: learning-curve plot skipped")


if __name__ == "__main__":
    main()
