"""Plots. matplotlib is imported inside each function, so the rest of the
project (and all tests) still work on a computer without matplotlib.
Every plot is drawn from numbers that a script just computed."""
from pathlib import Path


def _plt():
    import matplotlib
    matplotlib.use("Agg")                 # draw to files, no window needed
    import matplotlib.pyplot as plt
    return plt


def matplotlib_available():
    try:
        _plt()
        return True
    except ImportError:
        return False


def plot_threshold_curves(curves, path, title="Dev set: precision and recall vs threshold"):
    """curves: dict model_name -> {"rows": sweep rows,
                                     "best_f1": row, "target": row or None}"""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, c in curves.items():
        t = [r["threshold"] for r in c["rows"]]
        line, = ax.plot(t, [r["precision"] for r in c["rows"]], label=f"{name} precision")
        ax.plot(t, [r["recall"] for r in c["rows"]], linestyle="--",
                color=line.get_color(), label=f"{name} recall")
        b = c["best_f1"]
        ax.scatter([b["threshold"]], [b["precision"]], marker="o", s=60,
                   color=line.get_color(), zorder=3)
        ax.annotate(f"best F1 @ {b['threshold']:.2f}", (b["threshold"], b["precision"]),
                    textcoords="offset points", xytext=(5, -15), fontsize=8)
        if c.get("target") is not None:
            r = c["target"]
            ax.scatter([r["threshold"]], [r["precision"]], marker="*", s=120,
                       color=line.get_color(), zorder=3)
            ax.annotate(f"99% precision @ {r['threshold']:.2f}", (r["threshold"], r["precision"]),
                        textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.axhline(0.99, color="grey", linewidth=0.8, linestyle=":", label="99% precision")
    ax.set_xlabel("threshold (predict spam if P(spam) >= threshold)")
    ax.set_ylabel("value")
    ax.set_ylim(0, 1.02)
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower left")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm, path, title):
    """cm = [[TN, FP], [FN, TP]]"""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center", fontsize=14,
                    color="white" if cm[i][j] > max(max(row) for row in cm) / 2 else "black")
    ax.set_xticks([0, 1], ["ham", "spam"])
    ax.set_yticks([0, 1], ["ham", "spam"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_learning_curve(history, path, title="Softmax training"):
    plt = _plt()
    fig, ax1 = plt.subplots(figsize=(7, 4))
    epochs = [h["epoch"] for h in history]
    ax1.plot(epochs, [h["train_loss"] for h in history], label="train loss")
    if "dev_loss" in history[0]:
        ax1.plot(epochs, [h["dev_loss"] for h in history], label="dev loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    if "dev_spam_f1" in history[0]:
        ax2 = ax1.twinx()
        ax2.plot(epochs, [h["dev_spam_f1"] for h in history], color="green",
                 linestyle=":", label="dev spam F1")
        ax2.set_ylabel("dev spam F1")
        ax2.legend(loc="center right", fontsize=8)
    ax1.legend(loc="upper right", fontsize=8)
    ax1.set_title(title)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
