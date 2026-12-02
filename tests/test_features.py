"""Vocabulary, bag-of-words and TF-IDF tests with hand-computed values."""
import math

import numpy as np
import pytest

from spamfilter.features import (FeaturePipeline, Vocabulary, bag_of_words,
                                 compute_idf, tfidf)
from spamfilter.tokenizer import tokenize


def test_vocabulary_min_count_and_order():
    docs = [["free", "prize", "now"], ["call", "me", "now"], ["free", "call"]]
    # counts: free 2, now 2, call 2, prize 1, me 1  -> keep count >= 2,
    # sort by count then alphabet: call, free, now
    vocab = Vocabulary.build(docs, min_count=2)
    assert vocab.tokens == ["call", "free", "now"]
    assert vocab.token_to_index == {"call": 0, "free": 1, "now": 2}


def test_bag_of_words_hand_matrix():
    docs = [["free", "prize", "now"], ["call", "me", "now"], ["free", "call"]]
    vocab = Vocabulary.build(docs, min_count=2)          # call, free, now
    X = bag_of_words(docs, vocab)
    expected = np.array([[0, 1, 1],
                         [1, 0, 1],
                         [1, 1, 0]], dtype=float)
    assert np.array_equal(X, expected)


def test_bag_of_words_counts_repeats_and_ignores_unknown():
    vocab = Vocabulary(["free", "now"])
    X = bag_of_words([["free", "free", "unknown", "now"]], vocab)
    assert X.tolist() == [[2.0, 1.0]]
    Xb = bag_of_words([["free", "free", "unknown", "now"]], vocab, binary=True)
    assert Xb.tolist() == [[1.0, 1.0]]


# Toy corpus for IDF: d1 = "a b", d2 = "a a c", d3 = "a"
TOY = [["a", "b"], ["a", "a", "c"], ["a"]]


def test_idf_hand_values():
    vocab = Vocabulary(["a", "b", "c"])
    X = bag_of_words(TOY, vocab)
    idf = compute_idf(X)
    # N = 3. df: a=3, b=1, c=1.
    # idf(a) = ln(4/4) + 1 = 1
    # idf(b) = idf(c) = ln(4/2) + 1 = 1 + ln 2 = 1.693147...
    assert idf == pytest.approx([1.0, 1 + math.log(2), 1 + math.log(2)])


def test_tfidf_hand_values():
    vocab = Vocabulary(["a", "b", "c"])
    X = bag_of_words(TOY, vocab)
    T = tfidf(X, compute_idf(X))
    k = 1 + math.log(2)                       # 1.693147
    # d1: [1, k, 0] / sqrt(1 + k^2)   = [0.508542, 0.861037, 0]
    # d2: [2, 0, k] / sqrt(4 + k^2)   = [0.763228, 0, 0.646129]
    # d3: [1, 0, 0]
    assert T[0] == pytest.approx([1 / math.sqrt(1 + k * k), k / math.sqrt(1 + k * k), 0])
    assert T[1] == pytest.approx([2 / math.sqrt(4 + k * k), 0, k / math.sqrt(4 + k * k)])
    assert T[2] == pytest.approx([1, 0, 0])
    assert T[0] == pytest.approx([0.508542, 0.861037, 0], abs=1e-6)
    assert T[1] == pytest.approx([0.763228, 0, 0.646129], abs=1e-6)


def test_tfidf_empty_row_stays_zero():
    T = tfidf(np.zeros((1, 3)), np.ones(3))
    assert T.tolist() == [[0.0, 0.0, 0.0]]


def test_pipeline_uses_train_only():
    train = ["free prize now", "free call now", "see you"]
    dev = ["brandnewword free"]
    pipe = FeaturePipeline(min_count=2).fit(train)
    assert pipe.vocab.tokens == ["free", "now"]        # "brandnewword" never enters
    assert pipe.counts(dev).tolist() == [[1.0, 0.0]]
    # IDF depends only on train: N = 3, df(free) = 2, df(now) = 2
    assert pipe.idf == pytest.approx([math.log(4 / 3) + 1] * 2)


def test_pipeline_save_load(tmp_path):
    pipe = FeaturePipeline(min_count=1).fit(["free prize", "call me"])
    pipe.save(tmp_path / "f.json")
    again = FeaturePipeline.load(tmp_path / "f.json")
    assert again.vocab.tokens == pipe.vocab.tokens
    assert np.allclose(again.idf, pipe.idf)


# Ten messages written for the cross-check (not from the dataset).
TEN = ["WIN a FREE prize now!!", "call me later", "Free entry, text WIN to 80086",
       "ok see you at 5", "you have won £1000 cash", "are you coming tonight?",
       "claim your free prize now", "lunch at 1? call me", "URGENT call 09061234567",
       "see you soon, love you"]


def test_cross_check_with_sklearn_tfidf():
    """Our TF-IDF must equal sklearn's TfidfVectorizer with the same tokenizer,
    the same vocabulary and its default settings (smooth_idf, l2 norm)."""
    sk = pytest.importorskip("sklearn.feature_extraction.text")
    pipe = FeaturePipeline(min_count=1).fit(TEN)
    ours = pipe.tfidf(TEN)
    vec = sk.TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                             vocabulary=pipe.vocab.tokens)
    theirs = vec.fit_transform(TEN).toarray()
    assert np.allclose(ours, theirs, atol=1e-6)
