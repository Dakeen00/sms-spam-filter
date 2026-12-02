from spamfilter.errors import collect_errors, save_errors_csv


def test_collect_errors_hand_example(tmp_path):
    texts = ["a", "b", "c", "d"]
    y = [1, 0, 1, 0]
    scores = [0.9, 0.8, 0.2, 0.1]            # threshold 0.5: b is FP, c is FN
    errors = collect_errors(texts, y, scores, 0.5)
    assert [(e["text"], e["type"]) for e in errors] == [("b", "false_positive"), ("c", "false_negative")]
    save_errors_csv(errors, tmp_path / "e.csv")
    assert "false_positive" in (tmp_path / "e.csv").read_text()
