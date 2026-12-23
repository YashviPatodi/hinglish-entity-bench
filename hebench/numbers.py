"""Extract numeric values from Hinglish / English / digit token sequences.

Scope (documented): digits; English number words in Roman script and as spoken in Devanagari
("सेवन नाइन" = 7 9, as in Lahaja's phone numbers); Hindi number words 0-99 in Devanagari
(including irregular ones such as तिरानवे = 93); Roman Hindi for 0-20 and round tens; and the
multipliers sau / hazaar / lakh / crore. Roman spellings of irregular Hindi numbers ("ikkis") and
fractions (डेढ़, ढाई) are NOT covered. See docs/LIMITATIONS.md.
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

# Devanagari Hindi 21-99 (irregular forms; common spelling variants included)
_DEV_21_99 = {
    21: "इक्कीस", 22: "बाईस", 23: "तेईस", 24: "चौबीस", 25: "पच्चीस", 26: "छब्बीस", 27: "सत्ताईस",
    28: "अट्ठाईस अठाईस", 29: "उनतीस", 31: "इकतीस इकत्तीस", 32: "बत्तीस", 33: "तैंतीस", 34: "चौंतीस",
    35: "पैंतीस", 36: "छत्तीस", 37: "सैंतीस", 38: "अड़तीस", 39: "उनतालीस", 41: "इकतालीस",
    42: "बयालीस", 43: "तैंतालीस", 44: "चवालीस चौवालीस", 45: "पैंतालीस", 46: "छियालीस", 47: "सैंतालीस",
    48: "अड़तालीस", 49: "उनचास", 51: "इक्यावन", 52: "बावन", 53: "तिरपन", 54: "चौवन", 55: "पचपन",
    56: "छप्पन", 57: "सत्तावन", 58: "अट्ठावन", 59: "उनसठ", 61: "इकसठ", 62: "बासठ", 63: "तिरसठ",
    64: "चौंसठ", 65: "पैंसठ", 66: "छियासठ", 67: "सड़सठ सरसठ", 68: "अड़सठ", 69: "उनहत्तर",
    71: "इकहत्तर", 72: "बहत्तर", 73: "तिहत्तर", 74: "चौहत्तर", 75: "पचहत्तर", 76: "छिहत्तर",
    77: "सतहत्तर", 78: "अठहत्तर", 79: "उन्यासी उनासी", 81: "इक्यासी", 82: "बयासी", 83: "तिरासी",
    84: "चौरासी", 85: "पचासी", 86: "छियासी", 87: "सत्तासी", 88: "अट्ठासी", 89: "नवासी नवासी",
    91: "इक्यानवे", 92: "बानवे", 93: "तिरानवे तिरानबे", 94: "चौरानवे", 95: "पचानवे पंचानवे",
    96: "छियानवे", 97: "सत्तानवे", 98: "अट्ठानवे", 99: "निन्यानवे",
}
for _v, _ws in _DEV_21_99.items():
    _add(_v, *_ws.split())

# English number words as spoken and written in Devanagari (phone numbers, "टू बीएचके")
_add(0, "ज़ीरो", "जीरो")
_add(1, "वन")
_add(2, "टू")
_add(3, "थ्री")
_add(4, "फ़ोर", "फोर")
_add(5, "फ़ाइव", "फाइव")
_add(6, "सिक्स")
_add(7, "सेवन")
_add(8, "एट")
_add(9, "नाइन")
_add(10, "टेन")
for _v, _ws in {11: "इलेवन", 12: "ट्वेल्व", 13: "थर्टीन", 14: "फोर्टीन फ़ोर्टीन", 15: "फिफ्टीन फ़िफ़्टीन",
                16: "सिक्सटीन", 17: "सेवनटीन", 18: "एटीन", 19: "नाइनटीन", 20: "ट्वेंटी",
                30: "थर्टी", 40: "फोर्टी फ़ोर्टी", 50: "फिफ्टी फ़िफ़्टी", 60: "सिक्सटी सिक्स्टी",
                70: "सेवेंटी सेवनटी", 80: "एटी", 90: "नाइंटी नाइनटी"}.items():
    _add(_v, *_ws.split())

_MULT_RAW = {
    "sau": 100, "सौ": 100, "hundred": 100,
    "hazaar": 1000, "hazar": 1000, "hajar": 1000, "हजार": 1000, "thousand": 1000,
    "lakh": 100000, "lac": 100000, "लाख": 100000,
    "crore": 10_000_000, "करोड़": 10_000_000, "करोड": 10_000_000,
    "हंड्रेड": 100, "थाउज़ेंड": 1000, "थाउजेंड": 1000,
}
MULT = {normalize_text(k): v for k, v in _MULT_RAW.items()}
WORDS = _RAW_WORDS
# also common non-number words: do = "give", ek = "a", saath = "with" (Roman only; साठ != साथ)
# वन = "forest", टू/एट are rare otherwise but short: count them only inside a number
_AMBIGUOUS = {normalize_text(w) for w in ("do", "ek", "दो", "एक", "saath", "वन", "टू", "एट")}
# an ambiguous word right before a unit or currency word is a number ("do kilo", "दो किलो", "ek packet")
NUMBER_CONTEXT = {normalize_text(w) for w in (
    "rupees rupee rupaye rupaiye rs inr रुपये रुपए रुपया रुपयों रूपये रु "
    "kilo kg kilogram gram grams litre liter litres packet packets dozen bottle bottles piece pieces "
    "किलो किलोग्राम ग्राम लीटर पैकेट दर्जन बोतल पीस डिब्बा डिब्बे"
).split()}
# English number words, Roman and Devanagari (used for "twenty five" and the price idiom
# "two ninety nine" = 299, "twelve ninety" = 1290)
_ENGLISH_TENS = {normalize_text(w) for w in (
    "twenty thirty forty fifty sixty seventy eighty ninety "
    "ट्वेंटी थर्टी फोर्टी फ़ोर्टी फिफ्टी फ़िफ़्टी सिक्सटी सिक्स्टी सेवेंटी सेवनटी एटी नाइंटी नाइनटी").split()}
_ENGLISH_ONES = {normalize_text(w) for w in (
    "one two three four five six seven eight nine वन टू थ्री फोर फ़ोर फाइव फ़ाइव सिक्स सेवन एट नाइन").split()}
_ENGLISH_TEENS = {normalize_text(w) for w in (
    "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen "
    "टेन इलेवन ट्वेल्व थर्टीन फोर्टीन फ़ोर्टीन फिफ्टीन फ़िफ़्टीन सिक्सटीन सेवनटीन एटीन नाइनटीन").split()}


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
            if (tok in _AMBIGUOUS and not active and nxt not in MULT and nxt not in NUMBER_CONTEXT
                    and nxt not in _ENGLISH_TENS and nxt not in _ENGLISH_TEENS):
                flush(i)
                continue
            kind, val = "unit", WORDS[tok]
        else:
            flush(i)
            continue

        hundreds_idiom = False
        if kind == "unit" and active and last_kind == "unit":
            english_combine = last_tok in _ENGLISH_TENS and tok in _ENGLISH_ONES
            # "two ninety (nine)": a lone English 1-19 then English tens/teens = hundreds
            hundreds_idiom = (i - start == 1 and total == 0 and last_tok in (_ENGLISH_ONES | _ENGLISH_TEENS)
                              and tok in (_ENGLISH_TENS | _ENGLISH_TEENS))
            if not (english_combine or hundreds_idiom):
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
        elif hundreds_idiom:
            cur = cur * 100 + val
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
