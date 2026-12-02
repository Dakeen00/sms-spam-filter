"""All fixed settings and file paths in one place.

If you want to change a setting (for example the random seed), change it
here so every script uses the same value.
"""
from pathlib import Path

# Project root = the folder that holds README.md (two levels above this file).
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Labels. We always use 1 for spam (the "positive" class) and 0 for ham.
HAM = 0
SPAM = 1
LABEL_TO_ID = {"ham": HAM, "spam": SPAM}
ID_TO_LABEL = {HAM: "ham", SPAM: "spam"}

# Fixed split: 70% train, 15% dev, 15% test, stratified by label.
SPLIT_SEED = 42
SPLIT_RATIOS = (0.70, 0.15, 0.15)

# Vocabulary: keep a token only if it appears at least this many times in train.
MIN_COUNT = 2

# Naive Bayes: Laplace smoothing values we try on dev.
NB_ALPHAS = [0.1, 0.5, 1.0]

# Softmax classifier: values we try on dev.
SOFTMAX_LEARNING_RATES = [0.5, 1.0, 2.0]
SOFTMAX_WEIGHT_DECAYS = [0.0, 1e-4, 1e-3]
SOFTMAX_MAX_EPOCHS = 100
SOFTMAX_BATCH_SIZE = 32
SOFTMAX_PATIENCE = 10      # early stopping: stop after this many epochs with no dev-F1 gain
SOFTMAX_SEED = 0

# Thresholds we sweep: 0.01, 0.02, ..., 0.99
THRESHOLDS = [round(i / 100, 2) for i in range(1, 100)]
TARGET_PRECISION = 0.99    # Stretch goal from the project card


class Paths:
    """Where every script reads and writes. Tests pass a temporary folder
    as `root` so they never touch the real data/ and results/ folders."""

    def __init__(self, root=PROJECT_ROOT, raw_path=None):
        root = Path(root)
        self.root = root
        self.raw = Path(raw_path) if raw_path else root / "data" / "raw" / "SMSSpamCollection"
        self.splits = root / "data" / "splits"
        self.results = root / "results"
        self.models = root / "models"
        # Files shared between scripts:
        self.features = self.models / "features.json"
        self.nb_model = self.models / "naive_bayes.npz"
        self.softmax_model = self.models / "softmax.npz"
        self.thresholds = self.results / "chosen_thresholds.json"
        self.test_lock = self.results / "TEST_RUN_DONE.json"
