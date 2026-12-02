"""Softmax classifier tests: hand values, shapes, gradient check, overfitting."""
import math

import numpy as np
import pytest

from spamfilter.softmax import SoftmaxClassifier, cross_entropy, one_hot, softmax


def test_softmax_hand_values():
    P = softmax(np.array([[0.0, 0.0], [0.0, math.log(3)]]))
    assert P[0] == pytest.approx([0.5, 0.5])
    assert P[1] == pytest.approx([0.25, 0.75])     # e^0 : e^ln3 = 1 : 3


def test_softmax_is_stable_for_big_numbers():
    P = softmax(np.array([[1000.0, 1001.0]]))
    assert not np.isnan(P).any()
    assert P[0] == pytest.approx(softmax(np.array([[0.0, 1.0]]))[0])


def test_cross_entropy_hand_value():
    P = np.array([[0.25, 0.75], [0.9, 0.1]])
    y = np.array([1, 0])
    # (-ln 0.75 - ln 0.9) / 2 = (0.287682 + 0.105361) / 2 = 0.196522
    assert cross_entropy(P, y) == pytest.approx((-math.log(0.75) - math.log(0.9)) / 2)


def test_one_hot():
    assert one_hot(np.array([1, 0])).tolist() == [[0, 1], [1, 0]]


def test_output_shape():
    model = SoftmaxClassifier(n_features=7)
    X = np.random.default_rng(1).random((5, 7))
    assert model.predict_proba(X).shape == (5, 2)
    assert model.predict_proba(X).sum(axis=1) == pytest.approx(np.ones(5))
    assert model.predict(X).shape == (5,)


def _numeric_gradient(model, X, y, eps=1e-6):
    """Change each weight a tiny bit and see how the loss changes."""
    dW = np.zeros_like(model.W)
    for i in range(model.W.shape[0]):
        for j in range(model.W.shape[1]):
            old = model.W[i, j]
            model.W[i, j] = old + eps; up = model.loss(X, y)
            model.W[i, j] = old - eps; down = model.loss(X, y)
            model.W[i, j] = old
            dW[i, j] = (up - down) / (2 * eps)
    db = np.zeros_like(model.b)
    for j in range(model.b.shape[0]):
        old = model.b[j]
        model.b[j] = old + eps; up = model.loss(X, y)
        model.b[j] = old - eps; down = model.loss(X, y)
        model.b[j] = old
        db[j] = (up - down) / (2 * eps)
    return dW, db


@pytest.mark.parametrize("weight_decay", [0.0, 0.1])
def test_gradient_matches_numerical_gradient(weight_decay):
    rng = np.random.default_rng(0)
    X = rng.random((6, 4))
    y = np.array([0, 1, 1, 0, 1, 0])
    model = SoftmaxClassifier(4, weight_decay=weight_decay, seed=3)
    model.W = rng.normal(size=(4, 2))
    dW, db = model.gradients(X, y)
    num_dW, num_db = _numeric_gradient(model, X, y)
    assert np.allclose(dW, num_dW, atol=1e-6)
    assert np.allclose(db, num_db, atol=1e-6)


def test_gradient_matches_pytorch_autograd():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    X = rng.random((6, 4)); y = np.array([0, 1, 1, 0, 1, 0])
    model = SoftmaxClassifier(4, weight_decay=0.1, seed=3)
    W = torch.tensor(model.W, requires_grad=True)
    b = torch.tensor(model.b, requires_grad=True)
    logits = torch.tensor(X) @ W + b
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor(y)) + 0.05 * (W ** 2).sum()
    loss.backward()
    dW, db = model.gradients(X, y)
    assert np.allclose(dW, W.grad.numpy(), atol=1e-8)
    assert np.allclose(db, b.grad.numpy(), atol=1e-8)


def test_can_overfit_20_messages():
    """A correct model + training loop must reach 100% on a tiny set it trains on."""
    rng = np.random.default_rng(0)
    X = rng.random((20, 10))
    y = np.array([0, 1] * 10)
    X[y == 1, 0] += 1.0                     # give spam a feature to learn
    model = SoftmaxClassifier(10, learning_rate=0.5, seed=0)
    start_loss = model.loss(X, y)
    model.fit(X, y, epochs=300, batch_size=5)
    losses = [h["train_loss"] for h in model.history]
    assert losses[-1] < start_loss / 5        # the loss fell a lot
    assert (model.predict(X) == y).all()      # 100% on the training set


def test_early_stopping_keeps_best_epoch():
    rng = np.random.default_rng(0)
    X = rng.random((40, 5)); y = np.array([0, 1] * 20); X[y == 1, 0] += 1.0
    model = SoftmaxClassifier(5, learning_rate=0.5, seed=0)
    model.fit(X[:30], y[:30], X[30:], y[30:], epochs=200, batch_size=8, patience=5)
    best = max(h["dev_spam_f1"] for h in model.history)
    assert model.history[model.best_epoch - 1]["dev_spam_f1"] == best
    assert len(model.history) <= 200


def test_save_load(tmp_path):
    model = SoftmaxClassifier(3, learning_rate=0.7, weight_decay=1e-3, seed=5)
    model.save(tmp_path / "s.npz")
    again = SoftmaxClassifier.load(tmp_path / "s.npz")
    assert np.allclose(again.W, model.W) and again.weight_decay == 1e-3
