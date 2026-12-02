"""Tokenizer tests. Every expected list was written by hand from the rules
in src/spamfilter/tokenizer.py."""
from spamfilter.tokenizer import tokenize


def test_design_doc_example():
    # Card example: lowercase, currency kept, number -> NUM, each "!" kept.
    assert tokenize("WIN £1000 now!!") == ["win", "£", "NUM", "now", "!", "!"]


def test_phone_number_becomes_num():
    assert tokenize("Call 08712460324 now") == ["call", "NUM", "now"]


def test_decimal_price():
    assert tokenize("£1.50 per msg") == ["£", "NUM", "per", "msg"]


def test_time_is_one_number():
    assert tokenize("10:30 ok?") == ["NUM", "ok"]          # "?" is dropped


def test_urls():
    assert tokenize("visit www.dbuk.net or http://wap.x.com/a") == ["visit", "URL", "or", "URL"]
    assert tokenize("Go to txt-2-shop.com today") == ["go", "to", "URL", "today"]


def test_email():
    assert tokenize("mail a.b@gmail.com") == ["mail", "EMAIL"]


def test_html_placeholder_and_curly_apostrophe():
    # The dataset writes <#> as &lt;#&gt; ; it hides a number.
    assert tokenize("I don’t know &lt;#&gt; mins") == ["i", "don't", "know", "NUM", "mins"]


def test_html_ampersand_is_dropped():
    assert tokenize("T&amp;C apply") == ["t", "c", "apply"]


def test_mixed_letters_and_digits_stay_words():
    # Not numbers, because a letter follows the digits.
    assert tokenize("fr33 pr1ze 2nite 150p") == ["fr33", "pr1ze", "2nite", "150p"]


def test_dollar_and_euro():
    assert tokenize("$5 or €5") == ["$", "NUM", "or", "€", "NUM"]


def test_empty_and_punctuation_only():
    assert tokenize("") == []
    assert tokenize("... ?? ,") == []


def test_special_tokens_never_clash_with_words():
    # The real word "url" stays lowercase; the special token is uppercase.
    assert tokenize("url num www.a.com 5") == ["url", "num", "URL", "NUM"]
