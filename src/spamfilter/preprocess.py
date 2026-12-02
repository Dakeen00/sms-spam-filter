"""Optional preprocessing after tokenization: stop-word removal and stemming.

Both are off by default, so the main models (E2, E3) are unchanged.
Script 10 turns them on to measure what each step adds or loses (dev only).

Special tokens (NUM, URL, EMAIL) and symbols (£ $ € !) are never changed.
"""

# Common English function words. We wrote this list ourselves; it is short
# on purpose, so every word in it can be justified.
STOP_WORDS = frozenset("""
a an the and or but if so of at by for with about to from in on into out up
down over under again then than too very just
i me my we our you your he him his she her it its they them their
am is are was were be been being have has had do does did
this that these those here there what which who whom when where why how
not no nor all any each few more most other some such only own same
can will would should could
""".split())

# Suffix rules, tried in this order. Each rule is (suffix, replacement).
# The first rule that matches is used, and only if at least 3 characters
# are left, so short words like "sing" or "red" are not cut.
SUFFIX_RULES = [
    ("sses", "ss"),     # classes -> class
    ("ies", "y"),       # replies -> reply
    ("ing", ""),        # calling -> call
    ("ed", ""),         # claimed -> claim
    ("ly", ""),         # quickly -> quick
    ("ness", ""),       # kindness -> kind
    ("ment", ""),       # payment -> pay
    ("s", ""),          # prizes -> prize   (but not "ss": "class" stays)
]
MIN_STEM_LENGTH = 3


def stem(word):
    """Rule-based suffix stripping. Only words made of letters are stemmed;
    anything with a digit ("fr33", "2nite", "150p") is left as it is."""
    if not word.isalpha() or not word.islower():
        return word                      # special token, symbol or mixed word
    for suffix, replacement in SUFFIX_RULES:
        if word.endswith(suffix):
            if suffix == "s" and word.endswith(("ss", "us", "is")):
                return word              # "class", "bonus", "this" stay
            base = word[: len(word) - len(suffix)] + replacement
            if len(base) >= MIN_STEM_LENGTH:
                return base
            return word
    return word


def preprocess(tokens, remove_stop_words=False, use_stemming=False):
    """Apply the chosen steps to one tokenized message."""
    if remove_stop_words:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    if use_stemming:
        tokens = [stem(t) for t in tokens]
    return tokens
