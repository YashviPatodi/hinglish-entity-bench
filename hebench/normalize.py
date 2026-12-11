"""Text normalisation shared by references, hypotheses and entity aliases.

Goals: make Roman and Devanagari text comparable at the token level without
hiding real recognition errors. We do NOT transliterate between scripts here;
script differences are handled by listing aliases for each entity.
"""
from __future__ import annotations

import re
import unicodedata

_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_DIGIT_COMMA = re.compile(r"(?<=\d),(?=\d)")
_DIGIT_LETTER = re.compile(r"(?<=[0-9])(?=[A-Za-z])|(?<=[A-Za-z])(?=[0-9])")
_NUKTA = "़"
_CHANDRABINDU = "ँ"
_ANUSVARA = "ं"


def normalize_text(text: str) -> str:
    """Lowercase, unify Devanagari variants, drop punctuation/symbols, split digits from letters."""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_DEV_DIGITS)
    text = text.replace(_NUKTA, "").replace(_CHANDRABINDU, _ANUSVARA)
    text = text.casefold()
    text = _DIGIT_COMMA.sub("", text)
    chars = []
    for ch in text:
        cat = unicodedata.category(ch)
        # keep letters, combining marks (Devanagari matras), numbers, whitespace
        if cat[0] in ("L", "M", "N") or ch.isspace():
            chars.append(ch)
        else:
            chars.append(" ")
    text = "".join(chars)
    text = _DIGIT_LETTER.sub(" ", text)
    return " ".join(text.split())


def tokenize(text: str) -> list[str]:
    return normalize_text(text).split()
