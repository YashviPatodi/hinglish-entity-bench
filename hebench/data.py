"""Manifest schema, loading, validation and leakage checks.

A manifest is a JSONL file; one utterance per line:
  id, audio, text, speaker, template, split, entities[]
Each entity: {"type": brand|product|price|qty, "canonical": str, "aliases": [str], "value": int?}
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .normalize import normalize_text

ENTITY_TYPES = ("brand", "product", "price", "qty")
SPLITS = ("train", "dev", "test", "unassigned")


@dataclass
class Entity:
    type: str
    canonical: str
    aliases: list[str] = field(default_factory=list)
    value: int | None = None


@dataclass
class Utterance:
    id: str
    audio: str
    text: str
    speaker: str
    template: str
    split: str
    entities: list[Entity]


def _entity_from_dict(d: dict) -> Entity:
    return Entity(
        type=d["type"],
        canonical=d.get("canonical", ""),
        aliases=list(d.get("aliases", [])),
        value=d.get("value"),
    )


def load_manifest(path: str | Path) -> list[Utterance]:
    items: list[Utterance] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                items.append(Utterance(
                    id=d["id"], audio=d.get("audio", ""), text=d["text"],
                    speaker=d.get("speaker", ""), template=d.get("template", ""),
                    split=d.get("split", "unassigned"),
                    entities=[_entity_from_dict(e) for e in d.get("entities", [])],
                ))
            except (KeyError, json.JSONDecodeError) as exc:
                raise ValueError(f"{path}:{lineno}: bad manifest line ({exc})") from exc
    return items


def save_manifest(items: list[Utterance], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for u in items:
            d = {
                "id": u.id, "audio": u.audio, "text": u.text, "speaker": u.speaker,
                "template": u.template, "split": u.split,
                "entities": [
                    {k: v for k, v in
                     {"type": e.type, "canonical": e.canonical, "aliases": e.aliases, "value": e.value}.items()
                     if v is not None}
                    for e in u.entities
                ],
            }
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def validate(items: list[Utterance], base_dir: str | Path | None = None,
             check_audio: bool = False) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors should block training/evaluation."""
    errors: list[str] = []
    warnings: list[str] = []
    seen: set[str] = set()
    for u in items:
        if u.id in seen:
            errors.append(f"duplicate id: {u.id}")
        seen.add(u.id)
        if not u.text.strip():
            errors.append(f"{u.id}: empty text")
        if u.split not in SPLITS:
            errors.append(f"{u.id}: bad split {u.split!r}")
        for e in u.entities:
            if e.type not in ENTITY_TYPES:
                errors.append(f"{u.id}: unknown entity type {e.type!r}")
            if e.type in ("price", "qty") and e.value is None:
                errors.append(f"{u.id}: {e.type} entity needs a numeric value")
            if e.type in ("brand", "product") and not (e.aliases or e.canonical):
                errors.append(f"{u.id}: {e.type} entity needs aliases")
        if check_audio and base_dir is not None:
            if not (Path(base_dir) / u.audio).exists():
                errors.append(f"{u.id}: audio file missing: {u.audio}")

    # leakage: identical normalised text across splits is an error
    text_splits: dict[str, set[str]] = defaultdict(set)
    for u in items:
        text_splits[normalize_text(u.text)].add(u.split)
    for text, splits in text_splits.items():
        assigned = splits - {"unassigned"}
        if len(assigned) > 1:
            errors.append(f"text appears in several splits {sorted(assigned)}: {text[:60]!r}")

    # speaker overlap between train and test is a warning (may be intended)
    by_split: dict[str, set[str]] = defaultdict(set)
    for u in items:
        by_split[u.split].add(u.speaker)
    overlap = by_split["train"] & by_split["test"] - {""}
    if overlap:
        warnings.append(f"speakers in both train and test: {sorted(overlap)}")
    template_overlap = (
        {u.template for u in items if u.split == "train"} & {u.template for u in items if u.split == "test"}
    ) - {""}
    if template_overlap:
        warnings.append(f"templates in both train and test: {sorted(template_overlap)}")
    for s in ("train", "dev", "test"):
        n = sum(1 for u in items if u.split == s)
        if 0 < n < 20:
            warnings.append(f"split {s} has only {n} utterances; confidence intervals will be wide")
    return errors, warnings


def apply_lexicon(items: list[Utterance], lexicon: dict) -> list[Utterance]:
    """Add the lexicon's current brand/product aliases to each entity (matched by canonical name).

    Aliases are copied into the manifest when prompts are generated, so without this an edit to
    data/lexicon.json would never reach re-scoring. Manifest aliases are kept (union), never removed.
    """
    table: dict[tuple[str, str], list[str]] = {}
    for etype, key in (("brand", "brands"), ("product", "products")):
        for entry in lexicon.get(key, []):
            table[(etype, entry["name"].casefold())] = list(entry.get("aliases", []))
    for u in items:
        for e in u.entities:
            extra = table.get((e.type, e.canonical.casefold()))
            if extra:
                e.aliases = list(dict.fromkeys([*e.aliases, *extra]))
    return items


def load_lexicon(path: str | Path | None) -> tuple[dict | None, str | None]:
    """Return (lexicon, sha256) or (None, None) if path is None/missing."""
    import hashlib
    if not path or not Path(path).exists():
        return None, None
    raw = Path(path).read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()
