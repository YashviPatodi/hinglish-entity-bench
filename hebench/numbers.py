"""Extract numeric values from Hinglish / English / digit token sequences.

Scope (deliberately narrow and documented): digits, English number words,
common Roman and Devanagari Hindi number words for 0-20 and round tens,
and the multipliers sau / hazaar / lakh. Irregular Hindi numbers such as
"ikkis" (21) are NOT covered, so the benchmark generator only uses round
prices and small quantities. See docs/LIMITATIONS.md.
"""
from __future__ import annotations

from .normalize import normalize_text

_RAW_WORDS: dict[str, int] = {}


def _add(value: int, *words: str) -> None:
    for w in words:
        _RAW_WORDS[normalize_text(w)] = value


# Hindi, Roman spellings and Devanagari
_add(0, "shunya", "zero", "शून्य")
_add(1, "ek", "one", "एक")
_add(2, "do", "two", "दो")
_add(3, "teen", "tin", "three", "तीन")
_add(4, "chaar", "char", "char", "four", "चार")
_add(5, "paanch", "panch", "paach", "five", "पांच", "पाँच")
_add(6, "chhe", "chhah", "chhey", "che", "six", "छह", "छः", "छे", "छ")
_add(7, "saat", "sat", "seven", "सात")
_add(8, "aath", "aat", "eight", "आठ")
_add(9, "nau", "nine", "नौ")
_add(10, "das", "dus", "ten", "दस")
_add(11, "gyarah", "eleven", "ग्यारह")
_add(12, "barah", "twelve", "बारह")
_add(13, "terah", "thirteen", "तेरह")
_add(14, "chaudah", "fourteen", "चौदह")
_add(15, "pandrah", "fifteen", "पंद्रह")
_add(16, "solah", "sixteen", "सोलह")
_add(17, "satrah", "seventeen", "सत्रह")
_add(18, "atharah", "eighteen", "अठारह")
_add(19, "unnis", "nineteen", "उन्नीस")
_add(20, "bees", "twenty", "बीस")
_add(30, "tees", "thirty", "तीस")
_add(40, "chalis", "forty", "चालीस")
_add(50, "pachas", "fifty", "पचास")
_add(60, "saath", "sixty", "साठ")
_add(70, "sattar", "seventy", "सत्तर")
_add(80, "assi", "eighty", "अस्सी")
_add(90, "nabbe", "ninety", "नब्बे")

_MULT_RAW = {
    "sau": 100, "सौ": 100, "hundred": 100,
    "hazaar": 1000, "hazar": 1000, "hajar": 1000, "हजार": 1000, "thousand": 1000,
    "lakh": 100000, "lac": 100000, "लाख": 100000,
}
MULT = {normalize_text(k): v for k, v in _MULT_RAW.items()}
WORDS = _RAW_WORDS
# also common non-number words: do = "give", ek = "a", saath = "with" (Roman only; साठ != साथ)
_AMBIGUOUS = {normalize_text(w) for w in ("do", "ek", "दो", "एक", "saath")}
_ENGLISH_TENS = {normalize_text(w) for w in ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")}
_ENGLISH_ONES = {normalize_text(w) for w in ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine")}


def _is_digits(tok: str) -> bool:
    return tok.isascii() and tok.isdigit()


def extract_numbers(tokens: list[str]) -> list[int]:
    """Return the integer values found in a normalised token list, in order."""
    spans = _scan(tokens)
    return [v for _, _, v in spans]


def _scan(tokens: list[str]) -> list[tuple[int, int, int]]:
    """Return (start, end_exclusive, value) for each number found."""
    out: list[tuple[int, int, int]] = []
    total = cur = 0
    active = False
    last_kind: str | None = None
    last_tok = ""
    start = 0

    def flush(end: int) -> None:
        nonlocal total, cur, active, last_kind
        if active:
            out.append((start, end, total + cur))
        total = cur = 0
        active = False
        last_kind = None

    for i, tok in enumerate(tokens):
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        if tok in MULT:
            kind, val = "mult", MULT[tok]
        elif _is_digits(tok):
            kind, val = "unit", int(tok)
        elif tok in WORDS:
            if tok in _AMBIGUOUS and not active and nxt not in MULT:
                flush(i)
                continue
            kind, val = "unit", WORDS[tok]
        else:
            flush(i)
            continue

        if kind == "unit" and active and last_kind == "unit":
            english_combine = last_tok in _ENGLISH_TENS and tok in _ENGLISH_ONES
            if not english_combine:
                flush(i)
        if not active:
            start = i
            active = True
        if kind == "mult":
            if val == 100:
                cur = (cur if cur else 1) * 100
            else:
                total += (cur if cur else 1) * val
                cur = 0
        else:
            cur += val
        last_kind = kind
        last_tok = tok
    flush(len(tokens))
    return out


def canonicalize_numbers(tokens: list[str]) -> list[str]:
    """Replace each detected number span with its digit string (used before WER)."""
    spans = _scan(tokens)
    if not spans:
        return list(tokens)
    out: list[str] = []
    pos = 0
    for s, e, v in spans:
        out.extend(tokens[pos:s])
        out.append(str(v))
        pos = e
    out.extend(tokens[pos:])
    return out
