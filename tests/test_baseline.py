from spamfilter.baseline import AlwaysHamClassifier
from spamfilter.metrics import evaluate


def test_always_ham():
    y = [0, 0, 0, 1]                         # 75% ham
    model = AlwaysHamClassifier().fit()
    pred = model.predict(4)
    assert pred.tolist() == [0, 0, 0, 0]
    assert model.predict_proba_spam(4).tolist() == [0.0] * 4
    m = evaluate(y, pred)
    assert m["accuracy"] == 0.75             # the accuracy trap: looks good...
    assert m["spam_recall"] == 0.0           # ...but catches no spam
    assert m["spam_f1"] == 0.0
