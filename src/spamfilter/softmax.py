"""Softmax classifier (multinomial logistic regression) on TF-IDF vectors,
written by us with NumPy. Two classes: 0 = ham, 1 = spam.

Model, for one message with feature vector x (length V):
    z = x W + b                 W has shape (V, 2), b has shape (2,)
    p = softmax(z)              p[c] = exp(z[c]) / sum_k exp(z[k])

Loss for a mini-batch of B messages (cross-entropy + L2 weight decay):
    loss = -(1/B) * sum_i log p_i[y_i]  +  (weight_decay / 2) * sum(W ** 2)

Gradient (derived by hand, checked numerically in tests/test_softmax.py):
    Y      = one-hot labels, shape (B, 2)
    dz     = (P - Y) / B
    dW     = X^T dz + weight_decay * W
    db     = sum of dz over the batch
  (The bias b gets no weight decay; that is the usual choice.)

Training = mini-batch gradient descent:
    W <- W - learning_rate * dW,   b <- b - learning_rate * db
with early stopping: after every epoch we measure spam F1 on dev, keep the
weights of the best epoch, and stop when dev F1 has not improved for
`patience` epochs. Dev is used for this choice; test is never touched.

We wrote the gradient by hand instead of using autograd. If PyTorch is
installed, tests/test_softmax.py checks it against PyTorch autograd.
"""
import numpy as np

from .config import SPAM
from .metrics import precision_recall_f1


def softmax(Z):
    """Row-wise softmax. We subtract the row max first so exp() never
    overflows; this does not change the result because softmax(z) ==
    softmax(z - constant)."""
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def cross_entropy(P, y):
    """Mean of -log P[i, y_i]. A tiny epsilon avoids log(0)."""
    eps = 1e-12
    return float(-np.mean(np.log(P[np.arange(len(y)), y] + eps)))


def one_hot(y, n_classes=2):
    Y = np.zeros((len(y), n_classes))
    Y[np.arange(len(y)), y] = 1.0
    return Y


class SoftmaxClassifier:
    def __init__(self, n_features, n_classes=2, learning_rate=1.0,
                 weight_decay=0.0, seed=0):
        rng = np.random.default_rng(seed)
        # Small random start so the two class columns are not identical.
        self.W = rng.normal(0.0, 0.01, size=(n_features, n_classes))
        self.b = np.zeros(n_classes)
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.seed = seed
        self.history = []          # one dict per epoch: losses and dev F1
        self.best_epoch = None

    # ----- forward pass ----------------------------------------------------

    def predict_proba(self, X):
        """Class probabilities, shape (n_messages, 2)."""
        return softmax(np.asarray(X) @ self.W + self.b)

    def predict_proba_spam(self, X):
        return self.predict_proba(X)[:, SPAM]

    def predict(self, X, threshold=0.5):
        return (self.predict_proba_spam(X) >= threshold).astype(int)

    # ----- loss and gradient ---------------------------------------------

    def loss(self, X, y):
        """Cross-entropy plus the L2 penalty (the number training minimises)."""
        P = self.predict_proba(X)
        return cross_entropy(P, y) + 0.5 * self.weight_decay * float(np.sum(self.W ** 2))

    def gradients(self, X, y):
        """Return (dW, db) for a batch, using the formulas in the docstring."""
        X = np.asarray(X)
        B = X.shape[0]
        P = self.predict_proba(X)
        dZ = (P - one_hot(y, P.shape[1])) / B
        dW = X.T @ dZ + self.weight_decay * self.W
        db = dZ.sum(axis=0)
        return dW, db

    # ----- training --------------------------------------------------------

    def fit(self, X_train, y_train, X_dev=None, y_dev=None, epochs=100,
            batch_size=32, patience=10):
        """Mini-batch gradient descent with early stopping on dev spam F1.

        If no dev data is given, it simply trains for `epochs` epochs.
        """
        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train).astype(int)
        rng = np.random.default_rng(self.seed)
        n = X_train.shape[0]

        best_f1 = -1.0
        best_params = (self.W.copy(), self.b.copy())
        epochs_without_gain = 0

        for epoch in range(1, epochs + 1):
            order = rng.permutation(n)               # new shuffle every epoch
            for start in range(0, n, batch_size):
                batch = order[start:start + batch_size]
                dW, db = self.gradients(X_train[batch], y_train[batch])
                self.W -= self.learning_rate * dW
                self.b -= self.learning_rate * db

            record = {"epoch": epoch, "train_loss": self.loss(X_train, y_train)}
            if X_dev is not None:
                record["dev_loss"] = self.loss(X_dev, y_dev)
                _, _, dev_f1 = precision_recall_f1(y_dev, self.predict(X_dev))
                record["dev_spam_f1"] = dev_f1
                if dev_f1 > best_f1:
                    best_f1 = dev_f1
                    best_params = (self.W.copy(), self.b.copy())
                    self.best_epoch = epoch
                    epochs_without_gain = 0
                else:
                    epochs_without_gain += 1
            self.history.append(record)
            if X_dev is not None and epochs_without_gain >= patience:
                break

        if X_dev is not None:
            self.W, self.b = best_params                 # go back to the best epoch
        else:
            self.best_epoch = len(self.history)
        return self

    # ----- explanations ----------------------------------------------------

    def explain(self, x, vocab, k=5):
        """For ONE message (TF-IDF vector x), the words that pushed most
        towards spam. A word's contribution to  z[spam] - z[ham]  is
        x[w] * (W[w, spam] - W[w, ham]). Returns (token, contribution) pairs."""
        x = np.asarray(x, dtype=np.float64).ravel()
        contrib = x * (self.W[:, SPAM] - self.W[:, 1 - SPAM])
        present = np.nonzero(x)[0]
        present = present[np.argsort(-contrib[present])]
        return [(vocab.tokens[j], float(contrib[j])) for j in present[:k]]

    # ----- saving ----------------------------------------------------------

    def save(self, path):
        np.savez(path, W=self.W, b=self.b, learning_rate=self.learning_rate,
                 weight_decay=self.weight_decay, seed=self.seed,
                 best_epoch=-1 if self.best_epoch is None else self.best_epoch)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        model = cls(n_features=data["W"].shape[0], n_classes=data["W"].shape[1],
                    learning_rate=float(data["learning_rate"]),
                    weight_decay=float(data["weight_decay"]), seed=int(data["seed"]))
        model.W = data["W"]
        model.b = data["b"]
        model.best_epoch = int(data["best_epoch"])
        return model
