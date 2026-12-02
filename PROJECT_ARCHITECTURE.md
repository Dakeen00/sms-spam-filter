# Project architecture

This file shows how the pieces of the project fit together. For a full
explanation of every file and algorithm, read `LEARNING_GUIDE.md`.

## 1. Folder layout

```
sms-spam-filter/
  README.md                  how to install, reproduce every number, run the demo
  LEARNING_GUIDE.md          the study guide (every file, every algorithm, viva questions)
  PROJECT_ARCHITECTURE.md    this file
  IMPLEMENTATION_LOG.md      who wrote which component + the test that proves it works
  requirements.txt           numpy, pytest, matplotlib, scikit-learn (cross-checks only)
  pytest.ini                 tells pytest that the tests are in tests/
  data/
    raw/SMSSpamCollection    the UCI file (5,574 lines) + its original readme
    splits/                  train.csv, dev.csv, test.csv   (made ONCE by script 01)
  src/spamfilter/            the Python package: all our algorithms
    config.py                every setting and every file path
    utils.py                 save_json / load_json
    data.py                  read raw file, remove duplicates, stratified split, protected test loading
    tokenizer.py             normalize + tokenize (regex)
    features.py              Vocabulary, bag_of_words, compute_idf, tfidf, FeaturePipeline
    baseline.py              AlwaysHamClassifier
    naive_bayes.py           MultinomialNaiveBayes
    softmax.py               softmax, cross_entropy, SoftmaxClassifier (hand-written gradient)
    metrics.py               confusion_matrix, precision_recall_f1, accuracy, evaluate
    threshold.py             sweep, best_f1_threshold, precision_target_threshold
    errors.py                collect_errors, save_errors_csv
    plots.py                 the three plots (needs matplotlib)
  scripts/                   one script per experiment; each one prints what it writes
    _common.py               makes "import spamfilter" work, reads --root
    01_make_split.py ... 09_summarize_results.py
  demo/
    app.py                   the explainable command-line demo
    demo_messages.txt        6 messages we wrote for the live demo
  tests/                     pytest unit tests (hand-computed examples) + one smoke test
  models/                    saved vocabulary/IDF and the two trained models
  results/                   every number and plot, written by the scripts
```

## 2. How one message travels through the system

```
 raw SMS text
     |
     v
 tokenizer.tokenize()            "WIN £1000 now!!" -> ['win', '£', 'NUM', 'now', '!', '!']
     |
     v
 FeaturePipeline  (vocabulary + IDF, learned from TRAIN only)
     |                                   |
     | .counts()                         | .tfidf()
     v                                   v
 count vector (bag of words)        TF-IDF vector (L2-normalised)
     |                                   |
     v                                   v
 MultinomialNaiveBayes              SoftmaxClassifier
 .predict_proba_spam()              .predict_proba_spam()
     |                                   |
     +---------------+-------------------+
                     |
                     v
          P(spam) between 0 and 1
                     |
                     v
     compare with the threshold chosen on DEV
          (results/chosen_thresholds.json)
                     |
                     v
              "spam" or "ham"
                     |
                     v
     .explain() -> the words that pushed the score towards spam
```

The baseline (`AlwaysHamClassifier`) skips all of this and always answers "ham".

## 3. Which script uses which data

| Script | Reads | Writes | Touches test? |
|---|---|---|---|
| 01_make_split.py | data/raw/SMSSpamCollection | data/splits/*.csv, results/split_summary.json, results/manual_inspection.txt | It creates test.csv but never looks at it again |
| 02_run_baseline.py | dev | results/baseline_dev.json | No |
| 03_run_naive_bayes.py | train, dev | models/features.json, models/naive_bayes.npz, results/naive_bayes_dev.json, results/nb_top_words.json | No |
| 04_run_softmax.py | train, dev, models/features.json | models/softmax.npz, results/softmax_dev.json, results/softmax_learning_curve.png | No |
| 05_threshold_sweep.py | dev, models/* | results/threshold_sweep_dev.json, results/chosen_thresholds.json, results/threshold_curves_dev.png | No |
| 06_error_analysis.py | dev, models/*, chosen thresholds | results/errors_dev_*.csv, results/errors_dev_summary.json | No |
| 08_stretch_obfuscation.py | dev, models/*, chosen thresholds | results/stretch_obfuscation_dev.json | No |
| 07_final_test_evaluation.py | **test**, models/*, chosen thresholds | results/final_test_results.json, results/results_table.md, results/confusion_matrix_test_*.png, results/TEST_RUN_DONE.json | **Yes, once.** A second run is refused unless you pass --rerun |
| 09_summarize_results.py | results/*.json | results/summary.md | Only reads the saved test results, if they exist |

## 4. Where each kind of data is used (the leakage rules)

| Thing | Learned from | Chosen using | Never uses |
|---|---|---|---|
| Duplicate removal | the whole raw file, before splitting (no labels used to choose anything) | - | - |
| Vocabulary (min count 2) | train | - | dev, test |
| IDF values | train | - | dev, test |
| Naive Bayes counts and priors | train | alpha on dev | test |
| Softmax weights | train | learning rate, weight decay, epoch (early stopping) on dev | test |
| Thresholds | - | dev | test |
| Final numbers | - | - | computed on test once, nothing is changed after |

Code that enforces these rules:
- `data.load_split("test", ...)` raises `PermissionError` unless `allow_test=True`, and only script 07 passes that.
- `FeaturePipeline.fit()` is only ever called on train texts (script 03), then saved and reused.
- Script 07 writes `results/TEST_RUN_DONE.json` and refuses a second run.
- Script 01 refuses to re-make the split if it already exists.

## 5. Module dependencies

```
config.py  <--- used by almost everything (labels, settings, paths)
utils.py   <--- features.py, scripts

tokenizer.py <--- features.py, scripts/06, demo
features.py  <--- scripts 03-08, demo
metrics.py   <--- softmax.py (dev F1 for early stopping), threshold.py, scripts
baseline.py, naive_bayes.py, softmax.py  <--- scripts, demo
threshold.py <--- script 05
errors.py    <--- script 06
plots.py     <--- scripts 04, 05, 07
```

No module imports scikit-learn or PyTorch. They appear only inside tests, as
optional cross-checks that are skipped if the library is not installed.
