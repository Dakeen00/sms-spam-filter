"""Tests for loading, duplicate removal and the stratified split."""
import pytest

from spamfilter.data import (load_raw, load_split, parse_lines, remove_duplicates,
                             save_split, split_summary, stratified_split)

# 5 hand-written lines: line 4 repeats line 1; line 5 has a tab inside the text.
TINY_FILE = (
    "ham\tsee you soon\n"
    "spam\tWIN a prize now\n"
    "ham\tok lar\n"
    "ham\tsee you soon\n"
    "spam\tcall now\tfree\n"
)


def test_parse_lines_hand_example():
    rows = parse_lines(TINY_FILE)
    assert rows == [("ham", "see you soon"), ("spam", "WIN a prize now"), ("ham", "ok lar"),
                    ("ham", "see you soon"), ("spam", "call now\tfree")]  # split at FIRST tab only


def test_load_raw_reads_utf8_file(tmp_path):
    p = tmp_path / "raw.txt"
    p.write_text("spam\tWin £100\nham\thi\n", encoding="utf-8")
    rows, encoding = load_raw(p)
    assert encoding == "utf-8"
    assert rows == [("spam", "Win £100"), ("ham", "hi")]


def test_load_raw_falls_back_to_latin1(tmp_path):
    p = tmp_path / "raw.txt"
    p.write_bytes("spam\tWin £100\n".encode("latin-1"))   # £ is byte 0xA3: not valid UTF-8
    rows, encoding = load_raw(p)
    assert encoding == "latin-1"
    assert rows == [("spam", "Win £100")]


def test_unknown_label_raises():
    with pytest.raises(ValueError):
        parse_lines("hamm\thello\n")


def test_line_without_tab_raises():
    with pytest.raises(ValueError):
        parse_lines("ham hello\n")


def test_remove_duplicates_hand_example():
    unique, report = remove_duplicates(parse_lines(TINY_FILE))
    assert len(unique) == 4
    assert report == {"rows_before": 5, "rows_after": 4, "duplicates_removed": 1,
                      "texts_with_conflicting_labels": 0}


def test_conflicting_labels_are_counted():
    rows = [("ham", "same text"), ("spam", "same text"), ("ham", "other")]
    unique, report = remove_duplicates(rows)
    assert unique == [("ham", "same text"), ("ham", "other")]   # first copy kept
    assert report["texts_with_conflicting_labels"] == 1


def _synthetic_rows(n_ham=100, n_spam=20):
    return [("ham", f"ham {i}") for i in range(n_ham)] + [("spam", f"spam {i}") for i in range(n_spam)]


def test_split_sizes_and_stratification():
    splits = stratified_split(_synthetic_rows(), (0.7, 0.15, 0.15), seed=42)
    s = split_summary(splits)
    # ham: 70 / 15 / 15, spam: 14 / 3 / 3 (hand-computed from the ratios)
    assert (s["train"]["ham"], s["dev"]["ham"], s["test"]["ham"]) == (70, 15, 15)
    assert (s["train"]["spam"], s["dev"]["spam"], s["test"]["spam"]) == (14, 3, 3)


def test_split_has_no_overlap_and_loses_nothing():
    rows = _synthetic_rows()
    splits = stratified_split(rows, (0.7, 0.15, 0.15), seed=42)
    texts = [set(t for _, t in splits[n]) for n in ("train", "dev", "test")]
    assert not (texts[0] & texts[1]) and not (texts[0] & texts[2]) and not (texts[1] & texts[2])
    assert sorted(texts[0] | texts[1] | texts[2]) == sorted(t for _, t in rows)


def test_split_is_reproducible():
    a = stratified_split(_synthetic_rows(), (0.7, 0.15, 0.15), seed=42)
    b = stratified_split(_synthetic_rows(), (0.7, 0.15, 0.15), seed=42)
    c = stratified_split(_synthetic_rows(), (0.7, 0.15, 0.15), seed=7)
    assert a == b
    assert a != c


def test_test_split_is_protected(tmp_path):
    for name in ("train", "dev", "test"):
        save_split([("ham", "hi, there"), ("spam", 'say "win"')], tmp_path / f"{name}.csv")
    texts, labels = load_split("dev", tmp_path)
    assert texts == ["hi, there", 'say "win"']      # commas and quotes survive the CSV
    assert labels.tolist() == [0, 1]
    with pytest.raises(PermissionError):
        load_split("test", tmp_path)
    texts, _ = load_split("test", tmp_path, allow_test=True)
    assert len(texts) == 2
