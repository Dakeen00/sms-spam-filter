"""Naive Bayes tests with a 4-message toy set computed by hand.

Toy training set (vocabulary order: free, call, me, prize, see):
    spam: "free prize"        -> free 1, prize 1
    spam: "free free call"    -> free 2, call 1
    ham : "call me"           -> call 1, me 1
    ham : "see me"            -> see 1, me 1

Priors: 2 spam, 2 ham -> P(spam) = P(ham) = 0.5
Spam word counts: free 3, call 1, me 0, prize 1, see 0  (total 5)
Ham  word counts: free 0, call 1, me 2, prize 0, see 1  (total 4)

alpha = 1, V = 5:
P(w|spam) = (count + 1) / (5 + 5)  -> free .4, call .2, me .1, prize .2, see .1
P(w|ham)  = (count + 1) / (4 + 5)  -> free 1/9, call 2/9, me 3/9, prize 1/9, see 2/9

Message "free call":
  spam: 0.5 * 0.4 * 0.2       = 0.04
  ham : 0.5 * (1/9) * (2/9)   = 1/81 = 0.012346
  P(spam | "free call") = 0.04 / (0.04 + 1/81) = 0.764151
"""
import math

import numpy as np
import pytest

from spamfilter.features import FeaturePipeline, Vocabulary, bag_of_words
from spamfilter.naive_bayes import MultinomialNaiveBayes

VOCAB = Vocabulary(["free", "call", "me", "prize", "see"])
DOCS = [["free", "prize"], ["free", "free", "call"], ["call", "me"], ["see", "me"]]
Y = np.array([1, 1, 0, 0])


def fitted(alpha=1.0):
    return MultinomialNaiveBayes(alpha=alpha).fit(bag_of_words(DOCS, VOCAB), Y)


def test_priors():
    nb = fitted()
    assert np.exp(nb.log_prior) == pytest.approx([0.5, 0.5])


def test_smoothed_word_probabilities():
    nb = fitted()
    assert np.exp(nb.log_likelihood[1]) == pytest.approx([0.4, 0.2, 0.1, 0.2, 0.1])
    assert np.exp(nb.log_likelihood[0]) == pytest.approx([1 / 9, 2 / 9, 3 / 9, 1 / 9, 2 / 9])


def test_posterior_hand_value():
    nb = fitted()
    x = bag_of_words([["free", "call"]], VOCAB)
    expected = 0.04 / (0.04 + 1 / 81)
    assert nb.predict_proba_spam(x)[0] == pytest.approx(expected)
    assert expected == pytest.approx(0.764151, abs=1e-6)
    assert nb.predict(x).tolist() == [1]


def test_joint_log_scores_are_sums_of_logs():
    nb = fitted()
    x = bag_of_words([["free", "call"]], VOCAB)
    scores = nb.joint_log_scores(x)[0]
    assert scores[1] == pytest.approx(math.log(0.5) + math.log(0.4) + math.log(0.2))
    assert scores[0] == pytest.approx(math.log(0.5) + math.log(1 / 9) + math.log(2 / 9))


def test_unseen_word_does_not_zero_out_with_smoothing():
    # "me" never appears in spam, but with alpha = 1, P(me|spam) = 0.1, not 0.
    nb = fitted()
    x = bag_of_words([["me"]], VOCAB)
    p = nb.predict_proba_spam(x)[0]
    assert 0 < p < 1
    # 0.5*0.1 / (0.5*0.1 + 0.5*3/9) = 0.1 / (0.1 + 1/3) = 0.230769
    assert p == pytest.approx(0.1 / (0.1 + 1 / 3))


def test_alpha_must_be_positive():
    with pytest.raises(ValueError):
        MultinomialNaiveBayes(alpha=0)


def test_long_message_does_not_underflow():
    # 2000 copies of "free": multiplying 0.4 ** 2000 underflows to 0.0,
    # but our log-space computation still gives a valid probability.
    nb = fitted()
    x = np.zeros((1, 5)); x[0, 0] = 2000
    assert 0.4 ** 2000 == 0.0
    p = nb.predict_proba_spam(x)[0]
    assert p == pytest.approx(1.0) and not np.isnan(p)


def test_explain_contributions_add_up():
    nb = fitted()
    x = bag_of_words([["free", "call", "me"]], VOCAB)[0]
    expl = nb.explain(x, VOCAB, k=5)
    assert [t for t, _, _ in expl] == ["free", "call", "me"]   # sorted by contribution
    total = sum(c for _, _, c in expl) + (nb.log_prior[1] - nb.log_prior[0])
    scores = nb.joint_log_scores(x[None, :])[0]
    assert total == pytest.approx(scores[1] - scores[0])
    # free: ln(.4 / (1/9)) = ln 3.6
    assert expl[0][2] == pytest.approx(math.log(3.6))


def test_save_load(tmp_path):
    nb = fitted(0.5)
    nb.save(tmp_path / "nb.npz")
    again = MultinomialNaiveBayes.load(tmp_path / "nb.npz")
    assert again.alpha == 0.5
    assert np.allclose(again.log_likelihood, nb.log_likelihood)


TEN = ["WIN a FREE prize now!!", "call me later", "Free entry, text WIN to 80086",
       "ok see you at 5", "you have won £1000 cash", "are you coming tonight?",
       "claim your free prize now", "lunch at 1? call me", "URGENT call 09061234567",
       "see you soon, love you"]
TEN_Y = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])


def test_cross_check_with_sklearn_multinomialnb():
    """On 10 messages, our probabilities equal sklearn's MultinomialNB."""
    nb_module = pytest.importorskip("sklearn.naive_bayes")
    pipe = FeaturePipeline(min_count=1).fit(TEN)
    X = pipe.counts(TEN)
    ours = MultinomialNaiveBayes(alpha=1.0).fit(X, TEN_Y)
    theirs = nb_module.MultinomialNB(alpha=1.0).fit(X, TEN_Y)
    assert np.allclose(ours.predict_proba_spam(X), theirs.predict_proba(X)[:, 1], atol=1e-9)
    assert ours.predict(X).tolist() == theirs.predict(X).tolist()
