"""Multinomial Naive Bayes, written by us with NumPy.

Training (fit) on count vectors X (messages x vocab) and labels y:

    prior(c)       = (number of messages of class c) / (number of messages)
    count(w, c)    = total count of word w in all messages of class c
    P(w | c)       = (count(w, c) + alpha) / (sum over all words of count(., c) + alpha * V)

  alpha is Laplace smoothing (V = vocabulary size). Without it, a word never
  seen in spam would get P(w | spam) = 0 and one word would make the whole
  message "impossible" as spam.

Prediction for a message with counts x:

    score(c) = log prior(c) + sum over words w of  x[w] * log P(w | c)

  We ADD logs instead of MULTIPLYING probabilities, because multiplying many
  small numbers underflows to 0.0 on a computer.

  P(spam | message) = exp(score(spam)) / (exp(score(ham)) + exp(score(spam)))
  computed in a safe way (subtract the max score first).
"""
import numpy as np

from .config import HAM, SPAM


class MultinomialNaiveBayes:
    def __init__(self, alpha=1.0):
        if alpha <= 0:
            raise ValueError("alpha must be > 0")
        self.alpha = alpha
        self.log_prior = None          # shape (2,): index 0 = ham, 1 = spam
        self.log_likelihood = None     # shape (2, V): log P(word | class)
        self.word_counts = None        # shape (2, V): raw counts (for explanations)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        V = X.shape[1]
        self.log_prior = np.zeros(2)
        self.log_likelihood = np.zeros((2, V))
        self.word_counts = np.zeros((2, V))
        for c in (HAM, SPAM):
            X_c = X[y == c]
            if X_c.shape[0] == 0:
                raise ValueError(f"no training messages of class {c}")
            self.log_prior[c] = np.log(X_c.shape[0] / X.shape[0])
            counts = X_c.sum(axis=0)                      # count(w, c) for every w
            self.word_counts[c] = counts
            smoothed = counts + self.alpha
            self.log_likelihood[c] = np.log(smoothed / smoothed.sum())
        return self

    def joint_log_scores(self, X):
        """score(c) for every message and class. Shape (n_messages, 2)."""
        X = np.asarray(X, dtype=np.float64)
        return X @ self.log_likelihood.T + self.log_prior

    def predict_proba_spam(self, X):
        """P(spam | message) for every message. Shape (n_messages,)."""
        scores = self.joint_log_scores(X)
        scores = scores - scores.max(axis=1, keepdims=True)   # safe exp
        exp_scores = np.exp(scores)
        return exp_scores[:, SPAM] / exp_scores.sum(axis=1)

    def predict(self, X, threshold=0.5):
        """Label 1 (spam) if P(spam) >= threshold, else 0 (ham)."""
        return (self.predict_proba_spam(X) >= threshold).astype(int)

    # ----- explanations ----------------------------------------------------

    def log_ratio(self):
        """log P(w | spam) - log P(w | ham) for every word.
        Positive -> the word pushes towards spam; negative -> towards ham."""
        return self.log_likelihood[SPAM] - self.log_likelihood[HAM]

    def top_words(self, vocab, k=15):
        """The k most spammy and k most hammy words, by log ratio."""
        ratio = self.log_ratio()
        order = np.argsort(ratio)
        spam_side = [(vocab.tokens[j], float(ratio[j])) for j in order[::-1][:k]]
        ham_side = [(vocab.tokens[j], float(ratio[j])) for j in order[:k]]
        return spam_side, ham_side

    def explain(self, x, vocab, k=5):
        """For ONE message (count vector x), which words pushed most towards spam.

        Each word's contribution to  score(spam) - score(ham)  is
        x[w] * log_ratio[w]. The contributions plus the prior difference add
        up exactly to score(spam) - score(ham).
        Returns a list of (token, count, contribution), largest first.
        """
        x = np.asarray(x, dtype=np.float64).ravel()
        contrib = x * self.log_ratio()
        present = np.nonzero(x)[0]
        present = present[np.argsort(-contrib[present])]
        return [(vocab.tokens[j], int(x[j]), float(contrib[j])) for j in present[:k]]

    # ----- saving ----------------------------------------------------------

    def save(self, path):
        np.savez(path, alpha=self.alpha, log_prior=self.log_prior,
                 log_likelihood=self.log_likelihood, word_counts=self.word_counts)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        model = cls(alpha=float(data["alpha"]))
        model.log_prior = data["log_prior"]
        model.log_likelihood = data["log_likelihood"]
        model.word_counts = data["word_counts"]
        return model
