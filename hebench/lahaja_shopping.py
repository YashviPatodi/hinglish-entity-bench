"""Lahaja-shopping: the voice-assistant shopping and payment commands of AI4Bharat Lahaja, with
brand / price / quantity entities labelled automatically from the reference text.

This replaces the self-recorded prompt set as the entity test set: Lahaja's speakers come from 19
native languages and 83 districts, so the set measures entity recognition across Indian accents.

Selection and labelling look ONLY at the reference transcripts (`text`, `normalized`), never at
any model output, and the rules below are fixed in code (their sha256 is recorded in source.json):

* an utterance is selected if its reference contains a commerce word (COMMERCE_WORDS) AND at
  least one entity;
* price  = a number followed by a currency word (रुपये ...);
* qty    = a number followed by a unit word (किलो, पैकेट ...);
* brand  = a BRANDS entry found in the transcriber's Roman glosses (`डव [Dove]` in `normalized`)
  or in Devanagari (BRANDS_DEVANAGARI). Each brand gets its Devanagari surface form AND its Roman
  spelling as aliases, so Hindi-mode (Devanagari) and English-mode (Roman) output both count.

Speakers are split into dev (alias mining only) and test, so no speaker is in both. The template
field holds the speaker's native language, which gives per-accent breakdowns in the reports.

  python -m hebench.lahaja_shopping --out data/external/lahaja_shopping
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import random
import re
from pathlib import Path
from typing import Iterable

from .data import Entity, Utterance, save_manifest, validate
from .external import LAHAJA_ID, MAX_SECONDS, _decode, _write_source, _write_wav
from .normalize import normalize_text, tokenize
from . import numbers as numbers_module
from .numbers import _scan

COMMERCE_WORDS = {normalize_text(w) for w in (
    "रुपये रुपए रुपया रुपयों रूपये रु ख़रीद ख़रीदना ख़रीदें ख़रीदो खरीद खरीदना खरीदें खरीदो ख़रीदारी ख़रीददारी "
    "खरीदारी खरीददारी ऑर्डर आर्डर कार्ट सूची लिस्ट रिचार्ज ट्रांसफ़र ट्रांसफर भुगतान पेमेंट बिल कीमत दाम "
    "डिलीवरी ऑफ़र ऑफर छूट डिस्काउंट किलो ग्राम लीटर पैकेट दर्जन बोतल वॉलेट यूपीआई कैशबैक"
).split()}

CURRENCY_WORDS = {normalize_text(w) for w in "रुपये रुपए रुपया रुपयों रूपये रु".split()}
UNIT_WORDS = {normalize_text(w) for w in (
    "किलो किलोग्राम ग्राम लीटर मिलीलीटर पैकेट पैकेट्स दर्जन बोतल बोतलें पीस डिब्बा डिब्बे पाउच "
    "kg kilo gram litre liter packet packets dozen bottle bottles piece pieces"
).split()}

# Roman names, matched against the bracketed glosses of `normalized` (case-insensitive, longest first)
BRANDS = [
    # payments, wallets, banks
    "paytm", "phonepe", "phone pe", "google pay", "gpay", "bhim", "amazon pay", "payu", "mobikwik",
    "freecharge", "ola money", "airtel money", "jio money", "cred", "razorpay", "sbi", "hdfc", "icici",
    "axis", "kotak", "yes bank", "pnb", "visa", "mastercard", "rupay", "paypal",
    # commerce, delivery, telecom, travel
    "amazon", "flipkart", "myntra", "ajio", "meesho", "nykaa", "snapdeal", "bigbasket", "big basket",
    "blinkit", "grofers", "zepto", "jiomart", "jio mart", "dmart", "swiggy", "zomato", "dunzo",
    "instamart", "reliance", "jio", "airtel", "vodafone", "idea", "bsnl", "tata sky", "dish tv", "ola",
    "uber", "rapido", "irctc", "makemytrip", "goibibo", "redbus", "netflix", "hotstar", "spotify",
    "youtube", "whatsapp",
    # food, grocery, personal care
    "dove", "nissin", "maggi", "nestle", "amul", "britannia", "parle", "haldiram", "haldirams",
    "bikaji", "lays", "kurkure", "bingo", "cadbury", "dairy milk", "kitkat", "oreo", "bournvita",
    "horlicks", "complan", "boost", "glucon d", "tang", "rasna", "coca cola", "coke", "pepsi", "sprite",
    "thums up", "fanta", "frooti", "maaza", "real", "tropicana", "kissan", "knorr", "ching's",
    "yippee", "top ramen", "sunfeast", "dark fantasy", "good day", "marie gold", "hide and seek",
    "aashirvaad", "fortune", "saffola", "tata", "tata salt", "everest", "mdh", "catch", "patanjali",
    "dabur", "colgate", "pepsodent", "closeup", "close up", "sensodyne", "lifebuoy", "lux", "dettol",
    "savlon", "pears", "santoor", "cinthol", "himalaya", "nivea", "ponds", "pond's", "lakme",
    "garnier", "loreal", "head and shoulders", "clinic plus", "sunsilk", "pantene", "dove beauty",
    "vim", "surf excel", "ariel", "tide", "rin", "wheel", "nirma", "harpic", "lizol", "colin",
    "good knight", "all out", "mortein", "hit", "odomos", "gillette", "whisper", "stayfree",
    "pampers", "huggies", "mamy poko", "red label", "taj mahal", "brooke bond", "tata tea", "nescafe",
    "bru", "kellogg's", "kelloggs", "quaker", "saffola oats", "mother dairy", "nandini", "aavin",
    "britannia good day", "domino's", "dominos", "pizza hut", "mcdonald's", "mcdonalds", "kfc",
    "subway", "burger king",
    # electronics, vehicles
    "samsung", "apple", "iphone", "redmi", "xiaomi", "oneplus", "vivo", "oppo", "realme", "nokia",
    "lenovo", "hp", "dell", "asus", "acer", "sony", "lg", "boat", "philips", "bajaj", "havells",
    "usha", "prestige", "pigeon", "butterfly", "hero", "honda", "maruti", "hyundai", "mahindra",
    "tvs", "royal enfield", "nike", "adidas", "puma", "bata", "titan", "fastrack",
]
# Hindi-origin brand names that transcribers may write without a Roman gloss
BRANDS_DEVANAGARI = {
    "अमूल": "amul", "पतंजलि": "patanjali", "हल्दीराम": "haldiram", "हल्दीराम्स": "haldirams",
    "पारले": "parle", "डाबर": "dabur", "बीकाजी": "bikaji", "आशीर्वाद": "aashirvaad", "नंदिनी": "nandini",
    "पेटीएम": "paytm", "फोनपे": "phonepe", "फ़ोनपे": "phonepe", "भीम": "bhim", "फ्लिपकार्ट": "flipkart",
    "अमेज़न": "amazon", "अमेजन": "amazon", "स्विगी": "swiggy", "ज़ोमैटो": "zomato", "जोमैटो": "zomato",
    "मैगी": "maggi", "ब्रिटानिया": "britannia", "कैडबरी": "cadbury", "कोलगेट": "colgate", "डेटॉल": "dettol",
    "लाइफबॉय": "lifebuoy", "सर्फ": "surf", "टाटा": "tata", "रिलायंस": "reliance", "जियो": "jio",
    "एयरटेल": "airtel",
}

_GLOSS = re.compile(r"(\S+)\s*\[([^\]]+)\]")
_BRAND_TOKENS = sorted({tuple(b.casefold().replace("'", "").split()) for b in BRANDS}, key=len, reverse=True)
_DEV_BRANDS = {normalize_text(k): v for k, v in BRANDS_DEVANAGARI.items()}


def rules_sha256() -> str:
    """Hash of the selection/labelling rules, recorded so a changed rule is visible in source.json."""
    parts = [json.dumps(sorted(COMMERCE_WORDS), ensure_ascii=False), json.dumps(sorted(CURRENCY_WORDS)),
             json.dumps(sorted(UNIT_WORDS)), json.dumps(sorted(BRANDS)),
             json.dumps(BRANDS_DEVANAGARI, ensure_ascii=False, sort_keys=True),
             inspect.getsource(label_entities), inspect.getsource(is_selected),
             inspect.getsource(numbers_module)]  # the number parser is part of the labelling rule
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def _glossed(normalized: str) -> list[tuple[str, str]]:
    """[(devanagari_word, roman_gloss)] in order, from 'डव [Dove] ब्यूटी [Beauty] ...'."""
    return [(dev, gloss.strip()) for dev, gloss in _GLOSS.findall(normalized or "")]


def _brand_entities(text: str, normalized: str) -> list[Entity]:
    found: dict[str, set[str]] = {}
    pairs = _glossed(normalized)
    glosses = [g.casefold().replace("'", "") for _, g in pairs]
    # Roman glosses may be one word per Devanagari word ("गूगल [Google] पे [Pay]") or joined
    i = 0
    while i < len(pairs):
        for toks in _BRAND_TOKENS:
            k = len(toks)
            window = glosses[i:i + k]
            if tuple(" ".join(window).split()) == toks:
                name = " ".join(toks)
                dev = " ".join(d for d, _ in pairs[i:i + k])
                found.setdefault(name, set()).update({dev, name, name.replace(" ", ""),
                                                      " ".join(g for _, g in pairs[i:i + k])})
                i += k - 1
                break
        i += 1
    for tok in tokenize(text):
        if tok in _DEV_BRANDS:
            name = _DEV_BRANDS[tok]
            found.setdefault(name, set()).update({tok, name})
    return [Entity("brand", name, sorted(a for a in aliases if a.strip()))
            for name, aliases in sorted(found.items())]


def label_entities(text: str, normalized: str = "") -> list[Entity]:
    toks = tokenize(text)
    out: list[Entity] = []
    for start, end, value in _scan(toks):
        nxt = toks[end] if end < len(toks) else ""
        if nxt in CURRENCY_WORDS:
            out.append(Entity("price", f"{value} rupees", value=value))
        elif nxt in UNIT_WORDS:
            out.append(Entity("qty", f"{value} {nxt}", value=value))
    return out + _brand_entities(text, normalized)


def is_selected(text: str, entities: list[Entity]) -> bool:
    return bool(entities) and any(t in COMMERCE_WORDS for t in tokenize(text))


def assign_dev_test(items: list[Utterance], dev_fraction: float = 0.2, seed: int = 13) -> dict:
    """Speaker-disjoint dev/test split. A sentence read in both splits keeps only its test copies."""
    speakers = sorted({u.speaker for u in items})
    rng = random.Random(seed)
    rng.shuffle(speakers)
    dev_speakers = set(speakers[:max(1, round(len(speakers) * dev_fraction))])
    for u in items:
        u.split = "dev" if u.speaker in dev_speakers else "test"
    test_texts = {normalize_text(u.text) for u in items if u.split == "test"}
    dropped = [u for u in items if u.split == "dev" and normalize_text(u.text) in test_texts]
    for u in dropped:
        items.remove(u)
    return {"dev_speakers": len(dev_speakers), "test_speakers": len(speakers) - len(dev_speakers),
            "dev_dropped_shared_text": len(dropped)}


def select_rows(rows: Iterable[dict]) -> Iterable[tuple[dict, list[Entity]]]:
    for row in rows:
        text = str(row.get("text") or "").strip()
        ents = label_entities(text, str(row.get("normalized") or ""))
        if text and is_selected(text, ents):
            yield row, ents


def build(out: str | Path, rows: Iterable[dict] | None = None, seed: int = 13) -> dict:
    """Stream Lahaja once: select by reference text, write audio only for selected rows."""
    out = Path(out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    if rows is None:
        from datasets import Audio, load_dataset
        rows = load_dataset(LAHAJA_ID, split="test", streaming=True).cast_column(
            "audio_filepath", Audio(decode=False))  # decode ourselves; avoids torchcodec/ffmpeg issues
    stats = {"rows_seen": 0, "selected": 0, "skipped_over_30s": 0}
    items: list[Utterance] = []
    groups: dict[str, str] = {}
    hours = 0.0

    def counted(it):
        for r in it:
            stats["rows_seen"] += 1
            yield r

    for row, ents in select_rows(counted(rows)):
        stats["selected"] += 1
        # row position in the test split: Lahaja's `fname` is NOT unique per clip
        uid = f"lshop{stats['rows_seen'] - 1:05d}"
        audio, sr = _decode(row["audio_filepath"])
        if len(audio) / sr > MAX_SECONDS:
            stats["skipped_over_30s"] += 1
            continue
        hours += _write_wav(out / "audio" / f"{uid}.wav", audio, sr) / 3600
        lang = str(row.get("native_language") or "")
        items.append(Utterance(uid, f"audio/{uid}.wav", str(row["text"]).strip(), str(row.get("sp_id") or ""),
                               lang, "test", ents))
        groups[uid] = str(row.get("native_state") or "")
    split_info = assign_dev_test(items, seed=seed)
    errors, warnings = validate(items)
    if errors:
        raise SystemExit("manifest errors:\n" + "\n".join(errors[:20]))
    save_manifest(items, out / "manifest.jsonl")
    (out / "ids.txt").write_text("\n".join(f"{u.id}\t{u.split}" for u in items) + "\n", encoding="utf-8")
    counts: dict[str, int] = {}
    for u in items:
        for e in u.entities:
            if u.split == "test":
                counts[e.type] = counts.get(e.type, 0) + 1
    test = [u for u in items if u.split == "test"]
    info = {
        "dataset": "Lahaja-shopping: AI4Bharat Lahaja (test) shopping/payment commands",
        "url": f"https://huggingface.co/datasets/{LAHAJA_ID}",
        "licence": "CC BY 4.0 (as stated in the dataset card body; the HF sidebar tag differs - check)",
        "rules_sha256": rules_sha256(), "seed": seed, **stats, **split_info,
        "n_utterances": len(items), "n_test": len(test), "n_dev": len(items) - len(test),
        "test_entities": counts, "hours": round(hours, 3),
        "test_native_languages": len({u.template for u in test}),
        "template_field": "speaker's native language (accent group)", "speaker_field": "sp_id",
        "note": "read speech; Devanagari references with English brand names written in Devanagari; "
                "entities labelled automatically from reference text (see hebench/lahaja_shopping.py)",
        "warnings": warnings,
    }
    _write_source(out, info)
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    print(json.dumps(build(args.out, seed=args.seed), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
