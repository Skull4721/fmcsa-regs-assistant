"""Tokenizing and light stemming shared by indexing, querying and highlighting."""

from __future__ import annotations

import re

TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")

_STOPWORD_TEXT = """
a about above after again all am an and any are as at be been before being below between both but by can could
did do does doing down during each few for from further had has have having he her here hers him his how i if
in into is it its itself just me more most my no nor not of off on once only or other our out over own same
she should so some such than that the their them then there these they this those through to too under until
up very was we were what when where which while who whom why will with would you your shall may must i'm im ok
okay get got gonna need let can't cant don't dont
"""
STOPWORDS = frozenset(_STOPWORD_TEXT.split())
# Words that look like stopwords but carry meaning in this domain.
KEEP = frozenset({"off", "on", "no", "not", "out", "before", "after", "under"})
STOPWORDS = STOPWORDS - KEEP


def stem(word: str) -> str:
    """A tiny, predictable suffix stripper (good enough for regulation English)."""
    w = word.lower()
    if len(w) <= 3 or w[0].isdigit():
        return w
    for suffix, min_len in (("ies", 5), ("ing", 6), ("ed", 5), ("es", 5), ("s", 4)):
        if w.endswith(suffix) and len(w) >= min_len:
            if suffix == "ies":
                return w[:-3] + "y"
            if suffix == "s" and w.endswith(("ss", "us", "is")):
                return w
            if suffix == "es" and not w.endswith(("ches", "shes", "xes", "sses")):
                return w[:-1]
            return w[: -len(suffix)]
    return w


def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    tokens = TOKEN_RE.findall(text.lower().replace("’", "'"))
    out = []
    for t in tokens:
        if not keep_stopwords and t in STOPWORDS:
            continue
        out.append(stem(t))
    return out
