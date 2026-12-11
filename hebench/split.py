"""Deterministic group-wise train/dev/test split (by speaker or by template)."""
from __future__ import annotations

import argparse
import random

from .data import Utterance, load_manifest, save_manifest, validate


def assign_splits(items: list[Utterance], by: str = "speaker", seed: int = 13,
                  fractions: tuple[float, float, float] = (0.6, 0.15, 0.25)) -> list[Utterance]:
    key = (lambda u: u.speaker) if by == "speaker" else (lambda u: u.template)
    groups = sorted({key(u) for u in items})
    if "" in groups:
        raise ValueError(f"every utterance needs a {by} to split by {by}")
    if len(groups) < 3:
        raise ValueError(f"need at least 3 distinct {by}s to make train/dev/test; found {len(groups)}")
    rng = random.Random(seed)
    rng.shuffle(groups)
    n = len(groups)
    n_test = max(1, round(n * fractions[2]))
    n_dev = max(1, round(n * fractions[1]))
    n_train = n - n_test - n_dev
    if n_train < 1:
        n_train, n_dev = n - n_test - 1, 1
    assignment = {}
    for i, g in enumerate(groups):
        assignment[g] = "train" if i < n_train else ("dev" if i < n_train + n_dev else "test")
    for u in items:
        u.split = assignment[key(u)]
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--by", choices=["speaker", "template"], default="speaker")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    items = assign_splits(load_manifest(args.manifest), by=args.by, seed=args.seed)
    save_manifest(items, args.out)
    errors, warnings = validate(items)
    counts = {s: sum(1 for u in items if u.split == s) for s in ("train", "dev", "test")}
    print("split sizes:", counts)
    for w in warnings:
        print("warning:", w)
    for e in errors:
        print("ERROR:", e)
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
