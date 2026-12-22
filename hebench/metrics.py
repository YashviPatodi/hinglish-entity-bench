"""Metrics: normalised WER and entity-level scores, with bootstrap confidence intervals."""
from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass

from .data import Entity, Utterance
from .normalize import normalize_text, tokenize
from .numbers import canonicalize_numbers, extract_numbers

ENTITY_TYPES = ("brand", "product", "price", "qty")


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


# Currency words are dropped before WER on BOTH sides: a prompt written "₹500" is spoken
# "500 rupees" / "paanch sau rupaye", and Whisper may write "Rs 500", "₹500" or "500 rupaye".
# The price itself is still compared (and scored separately as an entity).
CURRENCY_WORDS = frozenset(normalize_text(w) for w in (
    "rs", "rupees", "rupee", "rupaye", "rupaiye", "rupay", "rupiya", "rupaya", "inr",
    "रुपये", "रुपए", "रुपया", "रुपैया", "रुपयों", "रु"))


def _wer_tokens(text: str) -> list[str]:
    return canonicalize_numbers([t for t in tokenize(text) if t not in CURRENCY_WORDS])


def wer_counts(ref: str, hyp: str) -> tuple[int, int]:
    """Return (edit_errors, reference_length) after normalisation, currency-word removal and
    number canonicalisation."""
    r = _wer_tokens(ref)
    h = _wer_tokens(hyp)
    return edit_distance(r, h), len(r)


def entity_hit(entity: Entity, hyp_text: str, hyp_numbers: list[int]) -> bool:
    if entity.type in ("price", "qty"):
        return entity.value in hyp_numbers
    padded = f" {hyp_text} "
    names = set(entity.aliases) | ({entity.canonical} if entity.canonical else set())
    return any(f" {normalize_text(n)} " in padded for n in names if normalize_text(n))


_DEVANAGARI = re.compile("[\u0900-\u097f]")
_LATIN_WORD = re.compile("^[a-z]+$")


def latin_word_counts(ref: str, hyp: str) -> tuple[int, int]:
    """For a MIXED-script reference (contains Devanagari): how many of its Roman-script words appear
    in the hypothesis (multiset overlap), out of how many. (0, 0) for single-script references.

    English words in code-switched speech are written in Roman letters by Whisper in both hi and en
    mode, so this compares runs across `--language` settings where WER cannot (WER is script-bound).
    """
    if not _DEVANAGARI.search(ref):
        return 0, 0
    ref_latin = Counter(t for t in tokenize(ref) if _LATIN_WORD.match(t))
    if not ref_latin:
        return 0, 0
    hyp_tokens = Counter(tokenize(hyp))
    return sum(min(c, hyp_tokens[t]) for t, c in ref_latin.items()), sum(ref_latin.values())


@dataclass
class UttScore:
    id: str
    errors: int
    ref_len: int
    hits: dict[str, int]
    totals: dict[str, int]
    all_ok: bool
    template: str
    speaker: str
    hyp_len: int = 0
    latin_hits: int = 0
    latin_total: int = 0


def score_utterance(u: Utterance, hyp: str) -> UttScore:
    errors, ref_len = wer_counts(u.text, hyp)
    latin_hits, latin_total = latin_word_counts(u.text, hyp)
    hyp_text = normalize_text(hyp)
    nums = extract_numbers(hyp_text.split())
    hits = {t: 0 for t in ENTITY_TYPES}
    totals = {t: 0 for t in ENTITY_TYPES}
    ok = True
    for e in u.entities:
        totals[e.type] += 1
        if entity_hit(e, hyp_text, nums):
            hits[e.type] += 1
        else:
            ok = False
    return UttScore(u.id, errors, ref_len, hits, totals, ok, u.template, u.speaker,
                    len(_wer_tokens(hyp)), latin_hits, latin_total)


def aggregate(scores: list[UttScore]) -> dict[str, float]:
    err = sum(s.errors for s in scores)
    ref = sum(s.ref_len for s in scores)
    out: dict[str, float] = {"wer": err / ref if ref else float("nan")}
    all_h = all_t = 0
    for t in ENTITY_TYPES:
        h = sum(s.hits[t] for s in scores)
        n = sum(s.totals[t] for s in scores)
        out[f"{t}_recall"] = h / n if n else float("nan")
        all_h += h
        all_t += n
    out["entity_recall"] = all_h / all_t if all_t else float("nan")
    # only utterances that have entities: an utterance with nothing to get right is not a success
    labelled = [s for s in scores if sum(s.totals.values())]
    out["utterance_all_entities_ok"] = (sum(s.all_ok for s in labelled) / len(labelled)
                                        if labelled else float("nan"))
    lt = sum(s.latin_total for s in scores)
    out["latin_word_recall"] = sum(s.latin_hits for s in scores) / lt if lt else float("nan")
    # hypotheses more than twice as long as the reference: usually Whisper repetition loops
    out["runaway_rate"] = (sum(s.hyp_len > 2 * s.ref_len for s in scores if s.ref_len) /
                           max(1, sum(1 for s in scores if s.ref_len))) if scores else float("nan")
    return out


CLUSTERS = ("none", "speaker", "template")


def _resampler(scores: list[UttScore], cluster: str | None):
    """Return a function rng -> list of indices: utterance-level, or whole clusters (speaker/template)
    resampled with replacement, which respects that utterances from one speaker/recording correlate."""
    n = len(scores)
    if not cluster or cluster == "none":
        return lambda rng: [rng.randrange(n) for _ in range(n)]
    if cluster not in CLUSTERS:
        raise ValueError(f"cluster must be one of {CLUSTERS}")
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(scores):
        groups.setdefault(getattr(s, cluster) or f"(none){i}", []).append(i)
    members = list(groups.values())
    g = len(members)
    return lambda rng: [i for _ in range(g) for i in members[rng.randrange(g)]]


def bootstrap_ci(scores: list[UttScore], n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05, cluster: str | None = None) -> dict[str, tuple[float, float]]:
    rng = random.Random(seed)
    draw = _resampler(scores, cluster)
    draws: dict[str, list[float]] = {}
    for _ in range(n_boot):
        sample = [scores[i] for i in draw(rng)]
        for k, v in aggregate(sample).items():
            if v == v:  # skip NaN
                draws.setdefault(k, []).append(v)
    ci = {}
    for k, vals in draws.items():
        vals.sort()
        lo = vals[int(alpha / 2 * len(vals))]
        hi = vals[min(len(vals) - 1, int((1 - alpha / 2) * len(vals)))]
        ci[k] = (lo, hi)
    return ci


def paired_bootstrap_diff(a: list[UttScore], b: list[UttScore], n_boot: int = 1000,
                          seed: int = 0, cluster: str | None = None) -> dict[str, dict[str, float]]:
    """Difference (b - a) per metric on the same utterances, with a 95% CI and P(diff > 0)."""
    ids_a = [s.id for s in a]
    if ids_a != [s.id for s in b]:
        raise ValueError("paired comparison needs the same utterances in the same order")
    rng = random.Random(seed)
    draw = _resampler(a, cluster)
    base = {k: aggregate(b)[k] - aggregate(a)[k] for k in aggregate(a)}
    draws: dict[str, list[float]] = {}
    for _ in range(n_boot):
        idx = draw(rng)
        ag, bg = aggregate([a[i] for i in idx]), aggregate([b[i] for i in idx])
        for k in ag:
            d = bg[k] - ag[k]
            if d == d:
                draws.setdefault(k, []).append(d)
    out = {}
    for k, vals in draws.items():
        vals.sort()
        out[k] = {
            "diff": base[k],
            "lo": vals[int(0.025 * len(vals))],
            "hi": vals[min(len(vals) - 1, int(0.975 * len(vals)))],
            "p_positive": sum(v > 0 for v in vals) / len(vals),
        }
    return out


def breakdown(scores: list[UttScore], key: str) -> dict[str, dict[str, float]]:
    groups: dict[str, list[UttScore]] = {}
    for s in scores:
        groups.setdefault(getattr(s, key) or "(none)", []).append(s)
    return {g: {**aggregate(v), "n": len(v)} for g, v in sorted(groups.items())}
