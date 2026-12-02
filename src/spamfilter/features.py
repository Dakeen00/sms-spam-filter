"""Vocabulary, bag-of-words count vectors, and TF-IDF vectors.

LEAKAGE RULE: the vocabulary and the IDF values are built from the TRAIN
split only. Dev and test messages are only *transformed* with them.
Words that appear only in dev/test are simply ignored (out-of-vocabulary).
"""
from collections import Counter

import numpy as np

from .config import MIN_COUNT
from .preprocess import preprocess
from .tokenizer import tokenize
from .utils import load_json, save_json


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

class Vocabulary:
    """A fixed list of tokens. Each token gets a column number (its index).

    tokens[i]        -> the token in column i
    token_to_index   -> dict: token -> column number
    """

    def __init__(self, tokens):
        self.tokens = list(tokens)
        self.token_to_index = {tok: i for i, tok in enumerate(self.tokens)}

    def __len__(self):
        return len(self.tokens)

    def __contains__(self, token):
        return token in self.token_to_index

    @classmethod
    def build(cls, token_lists, min_count=MIN_COUNT):
        """Build a vocabulary from a list of tokenized messages.

        - Count how many times each token appears in total.
        - Keep tokens with count >= min_count (rare tokens are mostly typos
          and names that do not help, and they make the model bigger).
        - Sort by count (largest first), then alphabetically, so the order
          is always the same on every computer.
        """
        counts = Counter()
        for tokens in token_lists:
            counts.update(tokens)
        kept = [tok for tok, c in counts.items() if c >= min_count]
        kept.sort(key=lambda tok: (-counts[tok], tok))
        return cls(kept)


# ---------------------------------------------------------------------------
# Bag of words
# ---------------------------------------------------------------------------

def bag_of_words(token_lists, vocab, binary=False):
    """Make the count matrix X with shape (number of messages, vocab size).

    X[i, j] = how many times vocab token j appears in message i.
    Tokens not in the vocabulary are ignored.
    If binary=True, X[i, j] is 1 if the token appears at all, else 0.
    """
    X = np.zeros((len(token_lists), len(vocab)), dtype=np.float64)
    for i, tokens in enumerate(token_lists):
        for tok in tokens:
            j = vocab.token_to_index.get(tok)
            if j is not None:
                X[i, j] += 1
    if binary:
        X = (X > 0).astype(np.float64)
    return X


# ---------------------------------------------------------------------------
# TF-IDF
# ---------------------------------------------------------------------------

def compute_idf(count_matrix):
    """Smoothed IDF for every column, computed from a (train) count matrix.

        df(t)  = number of messages that contain token t at least once
        N      = number of messages
        idf(t) = ln((1 + N) / (1 + df(t))) + 1

    The "+1" inside the fraction acts like one extra message that contains
    every token, so we never divide by zero. The "+1" at the end keeps a
    token that is in every message from getting weight 0.
    """
    N = count_matrix.shape[0]
    df = (count_matrix > 0).sum(axis=0)
    return np.log((1.0 + N) / (1.0 + df)) + 1.0


def tfidf(count_matrix, idf, normalize=True):
    """TF-IDF matrix: tf (the raw count) times idf, then each row is scaled
    to length 1 (L2 normalization), so long and short messages are
    comparable. A row of all zeros stays all zeros.
    """
    X = count_matrix * idf                       # broadcast idf over every row
    if normalize:
        norms = np.sqrt((X ** 2).sum(axis=1, keepdims=True))
        norms[norms == 0] = 1.0                  # avoid division by zero
        X = X / norms
    return X


# ---------------------------------------------------------------------------
# Feature pipeline: tokenizer + vocabulary + IDF, fitted on train only
# ---------------------------------------------------------------------------

class FeaturePipeline:
    """Holds everything that is learned from the training texts:
    the vocabulary and the IDF vector.

    Usage:
        pipe = FeaturePipeline().fit(train_texts)
        X_counts_dev = pipe.counts(dev_texts)    # for Naive Bayes
        X_tfidf_dev  = pipe.tfidf(dev_texts)     # for the softmax classifier
    """

    def __init__(self, min_count=MIN_COUNT, remove_stop_words=False, use_stemming=False):
        self.min_count = min_count
        self.remove_stop_words = remove_stop_words   # off for the main models
        self.use_stemming = use_stemming             # (used by script 10)
        self.vocab = None
        self.idf = None

    def tokens(self, text):
        return preprocess(tokenize(text), self.remove_stop_words, self.use_stemming)

    def fit(self, train_texts):
        token_lists = [self.tokens(t) for t in train_texts]
        self.vocab = Vocabulary.build(token_lists, self.min_count)
        train_counts = bag_of_words(token_lists, self.vocab)
        self.idf = compute_idf(train_counts)
        return self

    def counts(self, texts, binary=False):
        return bag_of_words([self.tokens(t) for t in texts], self.vocab, binary)

    def tfidf(self, texts):
        return tfidf(self.counts(texts), self.idf)

    def save(self, path):
        save_json({"min_count": self.min_count,
                   "remove_stop_words": self.remove_stop_words,
                   "use_stemming": self.use_stemming,
                   "tokens": self.vocab.tokens,
                   "idf": self.idf.tolist()}, path)

    @classmethod
    def load(cls, path):
        data = load_json(path)
        pipe = cls(min_count=data["min_count"],
                   remove_stop_words=data.get("remove_stop_words", False),
                   use_stemming=data.get("use_stemming", False))
        pipe.vocab = Vocabulary(data["tokens"])
        pipe.idf = np.array(data["idf"], dtype=np.float64)
        return pipe
