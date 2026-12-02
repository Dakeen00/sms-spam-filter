# SMS Spam Filter (CAI4201 NLP, project P16)

We classify SMS messages as spam or ham (not spam) with two models that we
wrote ourselves: multinomial Naive Bayes on bag-of-words counts, and a
softmax classifier on TF-IDF vectors. We compare them with an always-ham
baseline, choose decision thresholds on the dev set, and test once.

- Data: UCI SMS Spam Collection v.1 (5,574 messages, 747 spam).
- Our own code: tokenizer, stop-word filter, stemmer, vocabulary, bag-of-words, TF-IDF, Naive Bayes,
  softmax classifier and its training loop, metrics, threshold selection.
- Libraries used by the models: Python standard library and NumPy only.
  scikit-learn is used only inside tests, to cross-check our TF-IDF, Naive
  Bayes and metrics. matplotlib is used only for plots.

## Results

Every number is written by a script into `results/`. Nothing is typed by hand.

- `results/summary.md` has the data counts, the dev results for every
  setting we tried, the chosen thresholds, the error counts and the Stretch
  result. Rebuild it with `python scripts/09_summarize_results.py`.
- `results/results_table.md` has the final comparison table on the test
  set. It exists only after script 07 has been run, which happens once.

## Setup

Python 3.10 or newer.

```
pip install -r requirements.txt
```

The dataset comes from the UCI Machine Learning Repository ("SMS Spam
Collection"). Put the file `SMSSpamCollection` in `data/raw/`. It is
already included in this repository with its original `readme`. That
readme allows free use if the paper is cited:

> Almeida, T.A., Gómez Hidalgo, J.M., Yamakami, A. Contributions to the Study
> of SMS Spam Filtering: New Collection and Results. ACM DOCENG'11, 2011.

## Reproduce every number

Run from the project folder, in this order:

| Command | What it does | Writes |
|---|---|---|
| `python scripts/01_make_split.py` | Reads the raw file, removes 403 exact duplicates, makes the fixed 70/15/15 stratified split (seed 42). Refuses to run again if the split exists. | `data/splits/*.csv`, `results/split_summary.json`, `results/manual_inspection.txt` |
| `python scripts/02_run_baseline.py` | Always-ham baseline on dev | `results/baseline_dev.json` |
| `python scripts/03_run_naive_bayes.py` | Builds vocabulary and IDF from train, tunes alpha on dev, saves the model | `models/features.json`, `models/naive_bayes.npz`, `results/naive_bayes_dev.json`, `results/nb_top_words.json` |
| `python scripts/04_run_softmax.py` | Trains the softmax classifier for 9 settings with early stopping on dev, keeps the best | `models/softmax.npz`, `results/softmax_dev.json`, `results/softmax_learning_curve.png` |
| `python scripts/05_threshold_sweep.py` | Precision/recall/F1 at thresholds 0.01 to 0.99 on dev, picks the best-F1 and the 99%-precision thresholds | `results/threshold_sweep_dev.json`, `results/chosen_thresholds.json`, `results/threshold_curves_dev.png` |
| `python scripts/06_error_analysis.py` | Saves every dev mistake with its text and score | `results/errors_dev_*.csv`, `results/errors_dev_summary.json` |
| `python scripts/08_stretch_obfuscation.py` | Stretch: spam recall on dev before and after disguising words (fr33 pr1z3) | `results/stretch_obfuscation_dev.json` |
| `python scripts/10_preprocessing_ablation.py` | Extra experiment: stop-word removal and stemming (our own list and suffix rules), 4 pipelines, both models retrained, dev only | `results/preprocessing_ablation_dev.json`, `results/preprocessing_ablation_dev.md` |
| `python scripts/07_final_test_evaluation.py` | **The single test-set run.** Run it only when all tuning is finished. A second run is refused. | `results/final_test_results.json`, `results/results_table.md`, `results/confusion_matrix_test_*.png`, `results/TEST_RUN_DONE.json` |
| `python scripts/09_summarize_results.py` | Collects everything into one Markdown file | `results/summary.md` |

Scripts 01 to 06 and 08 take a few seconds each on a laptop. The plots are
skipped, with a message, if matplotlib is not installed.

## Run the tests

```
python -m pytest
```

The tests use small hand-computed examples (see `IMPLEMENTATION_LOG.md`).
Four tests compare our code with scikit-learn or PyTorch. They are skipped
automatically if those libraries are not installed.

## Run the demo

After scripts 01 to 05:

```
python demo/app.py                               # type messages, empty line to quit
python demo/app.py --message "WIN a free prize"  # one message
python demo/app.py --file demo/demo_messages.txt # the 6 prepared demo messages
```

For each message the demo shows the tokens, the words the models do not know,
P(spam) from both models, the verdict at the threshold chosen on dev, and
the five words with the largest real contribution to each model's score.

## Team

Two students. See `IMPLEMENTATION_LOG.md` for who wrote which component and
the test that proves it works. To understand the code, read
`PROJECT_ARCHITECTURE.md` first, then `LEARNING_GUIDE.md`.
