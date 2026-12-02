from spamfilter.features import FeaturePipeline
from spamfilter.preprocess import preprocess, stem
from spamfilter.tokenizer import tokenize


def test_stem_hand_examples():
    cases = {"classes": "class", "replies": "reply", "calling": "call",
             "claimed": "claim", "prizes": "prize", "class": "class",
             "bonus": "bonus", "sing": "sing", "red": "red", "is": "is"}
    for word, expected in cases.items():
        assert stem(word) == expected, word


def test_stem_leaves_special_and_mixed_tokens():
    for tok in ["NUM", "URL", "EMAIL", "£", "!", "fr33", "2nite", "150p"]:
        assert stem(tok) == tok


def test_preprocess_design_example():
    tokens = tokenize("You have WON the prizes! Call now")
    assert tokens == ["you", "have", "won", "the", "prizes", "!", "call", "now"]
    assert preprocess(tokens, remove_stop_words=True) == ["won", "prizes", "!", "call", "now"]
    assert preprocess(tokens, remove_stop_words=True, use_stemming=True) == \
        ["won", "prize", "!", "call", "now"]


def test_default_pipeline_is_unchanged():
    texts = ["free calls now", "call me later", "free free prize"]
    plain = FeaturePipeline(min_count=1).fit(texts)
    assert plain.vocab.tokens == ["free", "call", "calls", "later", "me", "now", "prize"]
    stemmed = FeaturePipeline(min_count=1, use_stemming=True).fit(texts)
    assert "calls" not in stemmed.vocab and stemmed.counts(["calls"])[0].sum() == 1


def test_pipeline_save_load_keeps_flags(tmp_path):
    pipe = FeaturePipeline(min_count=1, remove_stop_words=True).fit(["the free prize"])
    pipe.save(tmp_path / "f.json")
    loaded = FeaturePipeline.load(tmp_path / "f.json")
    assert loaded.remove_stop_words and not loaded.use_stemming
    assert loaded.vocab.tokens == ["free", "prize"]
