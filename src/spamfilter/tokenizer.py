"""Our tokenizer: turns one SMS message into a list of tokens.

Steps (in this order):
  1. Decode HTML entities. The dataset writes "<" as "&lt;", "&" as "&amp;".
  2. Make all curly apostrophes a normal apostrophe (' ).
  3. Lowercase everything.
  4. Find tokens with ONE regular expression that has six alternatives:
        placeholder  <#>, <decimal>, <time>, <url>, <email>  (the dataset
                     authors used these to hide real numbers, times, links)
        email        name@site.com             -> token "EMAIL"
        url          http://..., www..., x.com   -> token "URL"
        number       1000, 1.50, 10:30           -> token "NUM"
        word         letters and digits, e.g. "free", "2nite", "fr33", "don't"
        symbol       one of  £ $ € !             -> kept as its own token
     Anything else (spaces, commas, dots, ?, etc.) is dropped.

Example:  "WIN £1000 now!!"  ->  ['win', '£', 'NUM', 'now', '!', '!']

The special tokens URL, NUM and EMAIL are UPPERCASE. Real words are always
lowercase after step 3, so a special token can never be confused with a
real word like "url" or "num".
"""
import html
import re

URL_TOKEN = "URL"
NUM_TOKEN = "NUM"
EMAIL_TOKEN = "EMAIL"

# Placeholders found in the raw data (after lowercasing), and what they become.
PLACEHOLDERS = {
    "<#>": NUM_TOKEN,
    "<decimal>": NUM_TOKEN,
    "<time>": NUM_TOKEN,
    "<url>": URL_TOKEN,
    "<email>": EMAIL_TOKEN,
}

# [^\W_] means "a letter or a digit" (any language), without the underscore.
_LETTER_OR_DIGIT = r"[^\W_]"

TOKEN_PATTERN = re.compile(
    r"(?P<placeholder><#>|<decimal>|<time>|<url>|<email>)"
    r"|(?P<email>[\w.+-]+@[\w-]+(?:\.[\w-]+)+)"
    r"|(?P<url>https?://\S+|www\.\S+"
    r"|\b[\w-]+(?:\.[\w-]+)*\.(?:com|net|org|biz|info|co\.uk|uk)\b\S*)"
    # A number is digits, maybe with . , or : inside (1.50, 1,000, 10:30).
    # The (?!...) part means "not directly followed by a letter or digit",
    # so "150p" or "2nite" are NOT numbers; they are matched as words below.
    r"|(?P<number>\d+(?:[.,:]\d+)*(?!" + _LETTER_OR_DIGIT + r"))"
    r"|(?P<word>" + _LETTER_OR_DIGIT + r"+(?:'" + _LETTER_OR_DIGIT + r"+)*)"
    r"|(?P<symbol>[£$€!])"
)

_APOSTROPHES = {"‘": "'", "’": "'", "\x91": "'", "\x92": "'"}


def normalize(text):
    """Steps 1 to 3: decode HTML entities, fix apostrophes, lowercase."""
    text = html.unescape(text)
    for curly, straight in _APOSTROPHES.items():
        text = text.replace(curly, straight)
    return text.lower()


def tokenize(text):
    """Turn a message into a list of tokens (see the module docstring)."""
    tokens = []
    for match in TOKEN_PATTERN.finditer(normalize(text)):
        kind = match.lastgroup          # name of the alternative that matched
        piece = match.group()
        if kind == "placeholder":
            tokens.append(PLACEHOLDERS[piece])
        elif kind == "email":
            tokens.append(EMAIL_TOKEN)
        elif kind == "url":
            tokens.append(URL_TOKEN)
        elif kind == "number":
            tokens.append(NUM_TOKEN)
        else:                           # "word" or "symbol"
            tokens.append(piece)
    return tokens
