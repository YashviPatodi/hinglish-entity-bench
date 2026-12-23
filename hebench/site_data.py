"""Build site/data.json for the website from result files.

Every number on the site comes from here: transcripts and metric JSONs in results/, the manifest,
and the English meanings in data/site_translations_en.json. Nothing is typed by hand. The build
fails if a test item has no English meaning or no model output, so nothing ships half-done.

    python -m hebench.site_data --manifest data/external/lahaja_shopping/manifest.jsonl --out site/data.json
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from .data import apply_lexicon, load_lexicon, load_manifest
from .metrics import entity_hit
from .normalize import normalize_text
from .numbers import extract_numbers


@dataclass
class Run:
    key: str
    label: str
    hyps: str | Path
    metrics: str | Path
    wer_meaningful: bool
    note: str = ""


R = "results/lahaja_shopping"
DEFAULT_RUNS = [
    Run("small-hi", "Whisper small, Hindi setting", f"{R}/lshop-small-hi.hyps.jsonl",
        f"{R}/lshop-small-hi.lexicon.json", True, "Standard OpenAI model."),
    Run("small-en", "Whisper small, English setting", f"{R}/lshop-small-en.hyps.jsonl",
        f"{R}/lshop-small-en.lexicon.json", False, "Standard OpenAI model. Translates instead of transcribing."),
    Run("hindi-small", "Whisper small, fine-tuned on Hindi", f"{R}/lshop-hindismall-hi.hyps.jsonl",
        f"{R}/lshop-hindismall-hi.json", True, "vasista22/whisper-hindi-small: same size, trained on public Hindi speech."),
    Run("hinglish-swift", "Whisper base, fine-tuned on Hinglish", f"{R}/lshop-hinglishswift-en.hyps.jsonl",
        f"{R}/lshop-hinglishswift-en.json", False, "Oriserve/Whisper-Hindi2Hinglish-Swift: smaller model, writes Hindi in Roman letters."),
]


def _read_hyps(path) -> dict[str, str]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                out[d["id"]] = d.get("hyp", "")
    return out


def build_site_data(manifest, runs: list[Run], translations, lexicon=None) -> dict:
    items = [u for u in load_manifest(manifest) if u.split == "test"]
    lex, _ = load_lexicon(lexicon)
    if lex:
        apply_lexicon(items, lex)
    tr = json.loads(Path(translations).read_text(encoding="utf-8"))
    missing = [u.id for u in items if not tr.get(u.id)]
    if missing:
        raise ValueError(f"no English meaning for: {', '.join(missing)}")

    hyps = {r.key: _read_hyps(r.hyps) for r in runs}
    for r in runs:
        gone = [u.id for u in items if u.id not in hyps[r.key]]
        if gone:
            raise ValueError(f"{r.key}: no output for {', '.join(gone)}")

    out_items = []
    for u in items:
        parsed = {}
        for r in runs:
            text = normalize_text(hyps[r.key][u.id])
            parsed[r.key] = (text, extract_numbers(text.split()))
        out_items.append({
            "id": u.id, "text": u.text, "en": tr[u.id], "native_language": u.template, "speaker": u.speaker,
            "entities": [{"type": e.type, "name": e.canonical, "value": e.value,
                          "hits": {k: entity_hit(e, *parsed[k]) for k in parsed}} for e in u.entities],
            "outputs": {r.key: hyps[r.key][u.id] for r in runs},
        })

    models, by_lang = [], {}
    for r in runs:
        m = json.loads(Path(r.metrics).read_text(encoding="utf-8"))
        models.append({"key": r.key, "label": r.label, "note": r.note, "wer_meaningful": r.wer_meaningful,
                       "metrics": m["metrics"], "ci95": m["ci95"]})
        for lang, v in m.get("by_template", {}).items():
            by_lang.setdefault(lang, {"n": v["n"]})[r.key] = v["entity_recall"]
    speakers = {lang: len({u.speaker for u in items if u.template == lang}) for lang in by_lang}
    for lang in by_lang:
        by_lang[lang]["speakers"] = speakers[lang]
    return {"n_items": len(out_items), "n_speakers": len({u.speaker for u in items}),
            "n_languages": len({u.template for u in items}), "models": models,
            "by_language": by_lang, "items": out_items}


def _no_nan(x):
    if isinstance(x, float) and x != x:
        return None
    if isinstance(x, dict):
        return {k: _no_nan(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_no_nan(v) for v in x]
    return x


def write_site_data(d: dict, path) -> None:
    """Write strict JSON: NaN (a metric with no items) becomes null, because browsers reject NaN."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(_no_nan(d), ensure_ascii=False, separators=(",", ":"), allow_nan=False),
                          encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="data/external/lahaja_shopping/manifest.jsonl")
    ap.add_argument("--translations", default="data/site_translations_en.json")
    ap.add_argument("--lexicon", default="data/lexicon_lahaja_shopping.json")
    ap.add_argument("--out", default="site/data.json")
    a = ap.parse_args(argv)
    d = build_site_data(a.manifest, DEFAULT_RUNS, a.translations, a.lexicon)
    write_site_data(d, a.out)
    print(f"wrote {a.out}: {d['n_items']} items, {len(d['models'])} models")


if __name__ == "__main__":
    main()
