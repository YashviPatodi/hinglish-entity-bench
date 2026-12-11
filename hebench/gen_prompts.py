"""Generate reading prompts + a manifest skeleton for recording.

Each prompt is assigned to ONE speaker (round robin) so that no sentence is recorded twice;
that keeps splits clean (see data.validate). Speakers record only their own prompts.

  python -m hebench.gen_prompts --n 150 --speakers s1,s2,s3,s4 --out data
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
from pathlib import Path

from .data import Entity, Utterance, save_manifest
from .normalize import normalize_text


def generate(lexicon: dict, n: int, speakers: list[str], seed: int = 7) -> list[Utterance]:
    rng = random.Random(seed)
    templates = lexicon["templates"]
    combos = []
    seen: set[str] = set()
    cycle = itertools.cycle(templates)
    attempts = 0
    while len(combos) < n and attempts < n * 200:
        attempts += 1
        t = next(cycle)
        brand = rng.choice(lexicon["brands"])
        product = rng.choice(lexicon["products"])
        price = rng.choice(lexicon["prices"])
        qty = rng.choice(lexicon["quantities"])
        text = t["text"].format(brand=brand["name"], product=product["name"],
                                price=f"₹{price}", price_n=str(price), qty=str(qty))
        key = normalize_text(text)
        if key in seen:
            continue
        seen.add(key)
        ents = []
        for et in t["entities"]:
            if et == "brand":
                ents.append(Entity("brand", brand["name"], brand["aliases"]))
            elif et == "product":
                ents.append(Entity("product", product["name"], product["aliases"]))
            elif et == "price":
                ents.append(Entity("price", f"{price}", [], price))
            elif et == "qty":
                ents.append(Entity("qty", f"{qty}", [], qty))
        combos.append((t["id"], text, ents))
    if len(combos) < n:
        raise ValueError(f"could only generate {len(combos)} unique prompts; add lexicon entries")
    items = []
    for i, (tid, text, ents) in enumerate(combos):
        uid = f"u{i:04d}"
        items.append(Utterance(uid, f"audio/{uid}.wav", text, speakers[i % len(speakers)], tid,
                               "unassigned", ents))
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lexicon", default="data/lexicon.json")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--speakers", default="s1,s2,s3,s4")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    lex = json.loads(Path(args.lexicon).read_text(encoding="utf-8"))
    items = generate(lex, args.n, args.speakers.split(","), args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_manifest(items, out / "manifest.jsonl")
    # utf-8-sig so Excel shows ₹ and Devanagari correctly when speakers open the sheet
    with open(out / "prompts.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "speaker", "read_this_aloud"])
        for u in items:
            w.writerow([u.id, u.speaker, u.text])
    print(f"wrote {len(items)} prompts to {out}/manifest.jsonl and {out}/prompts.csv")


if __name__ == "__main__":
    main()
