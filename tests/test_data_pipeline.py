import json
import subprocess
import sys

import pytest

from hebench.data import load_manifest, save_manifest, validate
from hebench.gen_prompts import generate
from hebench.split import assign_splits

LEX = json.load(open("data/lexicon.json", encoding="utf-8"))


def test_generation_is_deterministic_and_unique():
    a = generate(LEX, 60, ["s1", "s2", "s3"], seed=1)
    b = generate(LEX, 60, ["s1", "s2", "s3"], seed=1)
    assert [u.text for u in a] == [u.text for u in b]
    assert len({u.text for u in a}) == 60


def test_all_generated_entities_are_recoverable_from_their_own_text():
    from hebench.metrics import score_utterance
    for u in generate(LEX, 100, ["s1", "s2", "s3"]):
        s = score_utterance(u, u.text)
        assert s.all_ok, (u.text, s)
        assert s.errors == 0


def test_speaker_split_has_no_overlap_and_validates():
    items = assign_splits(generate(LEX, 90, ["s1", "s2", "s3", "s4"]), by="speaker")
    errors, warnings = validate(items)
    assert not errors
    sp = {s: {u.speaker for u in items if u.split == s} for s in ("train", "dev", "test")}
    assert not (sp["train"] & sp["test"]) and not (sp["train"] & sp["dev"]) and not (sp["dev"] & sp["test"])


def test_split_needs_three_groups():
    with pytest.raises(ValueError):
        assign_splits(generate(LEX, 30, ["s1", "s2"]), by="speaker")


def test_leakage_detected():
    items = assign_splits(generate(LEX, 60, ["s1", "s2", "s3"]), by="speaker")
    train = next(u for u in items if u.split == "train")
    test = next(u for u in items if u.split == "test")
    test.text = train.text
    errors, _ = validate(items)
    assert any("several splits" in e for e in errors)


def test_roundtrip(tmp_path):
    items = assign_splits(generate(LEX, 30, ["s1", "s2", "s3"]), by="speaker")
    p = tmp_path / "m.jsonl"
    save_manifest(items, p)
    back = load_manifest(p)
    assert [u.id for u in back] == [u.id for u in items]
    assert back[0].entities[0].type == items[0].entities[0].type
