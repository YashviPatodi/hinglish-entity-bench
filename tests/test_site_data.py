"""Website data builder: every number comes from result files; nothing ships untranslated."""
import json

import pytest

from hebench.site_data import Run, build_site_data


def _write(tmp_path, name, obj, jsonl=False):
    p = tmp_path / name
    with open(p, "w", encoding="utf-8") as f:
        if jsonl:
            for o in obj:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
        else:
            json.dump(obj, f, ensure_ascii=False)
    return p


@pytest.fixture
def setup(tmp_path):
    manifest = _write(tmp_path, "m.jsonl", [
        {"id": "a", "text": "नौ हज़ार रुपये टाटा को भेजो", "speaker": "s1", "template": "Tamil", "split": "test",
         "entities": [{"type": "price", "canonical": "9000 rupees", "value": 9000, "aliases": []},
                      {"type": "brand", "canonical": "tata", "aliases": ["tata", "टाटा"]}]},
        {"id": "b", "text": "दो किलो चीनी", "speaker": "s2", "template": "Hindi", "split": "test",
         "entities": [{"type": "qty", "canonical": "2 kg", "value": 2, "aliases": []}]},
        {"id": "c", "text": "dev only", "speaker": "s3", "template": "Hindi", "split": "dev", "entities": []},
    ], jsonl=True)
    hyps = _write(tmp_path, "h.jsonl", [{"id": "a", "hyp": "Rs 9000 to Tata"}, {"id": "b", "hyp": ""}], jsonl=True)
    metrics = _write(tmp_path, "r.json", {
        "metrics": {"entity_recall": 0.5, "wer": 0.9},
        "ci95": {"entity_recall": [0.2, 0.8], "wer": [0.7, 1.1]},
        "by_template": {"Tamil": {"n": 1, "entity_recall": 1.0}, "Hindi": {"n": 1, "entity_recall": 0.0}},
    })
    tr = _write(tmp_path, "t.json", {"_note": "x", "a": "Send nine thousand rupees to Tata", "b": "Two kilos of sugar"})
    return manifest, hyps, metrics, tr


def test_builds_items_with_per_entity_hits(setup):
    manifest, hyps, metrics, tr = setup
    d = build_site_data(manifest, [Run("m1", "Model 1", hyps, metrics, wer_meaningful=True)], tr)
    assert [i["id"] for i in d["items"]] == ["a", "b"]          # test split only, dev excluded
    a = d["items"][0]
    assert a["en"] == "Send nine thousand rupees to Tata"
    assert a["native_language"] == "Tamil"
    assert [e["hits"]["m1"] for e in a["entities"]] == [True, True]
    assert a["outputs"]["m1"] == "Rs 9000 to Tata"
    b = d["items"][1]
    assert b["entities"][0]["hits"]["m1"] is False                # empty output counts as a miss
    assert b["outputs"]["m1"] == ""


def test_summary_numbers_copied_from_result_files(setup):
    manifest, hyps, metrics, tr = setup
    d = build_site_data(manifest, [Run("m1", "Model 1", hyps, metrics, wer_meaningful=False)], tr)
    m = d["models"][0]
    assert m["key"] == "m1" and m["label"] == "Model 1"
    assert m["metrics"]["entity_recall"] == 0.5 and m["ci95"]["entity_recall"] == [0.2, 0.8]
    assert m["wer_meaningful"] is False
    assert d["by_language"]["Tamil"]["m1"] == 1.0
    assert d["by_language"]["Tamil"]["n"] == 1


def test_missing_translation_fails(setup, tmp_path):
    manifest, hyps, metrics, _ = setup
    tr = _write(tmp_path, "t2.json", {"a": "only a"})
    with pytest.raises(ValueError, match="b"):
        build_site_data(manifest, [Run("m1", "Model 1", hyps, metrics, wer_meaningful=True)], tr)


def test_missing_hypothesis_fails(setup, tmp_path):
    manifest, _, metrics, tr = setup
    hyps = _write(tmp_path, "h2.jsonl", [{"id": "a", "hyp": "x"}], jsonl=True)
    with pytest.raises(ValueError, match="b"):
        build_site_data(manifest, [Run("m1", "Model 1", hyps, metrics, wer_meaningful=True)], tr)


def test_output_is_strict_json_without_nan(setup, tmp_path):
    """Browsers reject NaN in JSON; metrics with no items (e.g. product recall) must become null."""
    from hebench.site_data import write_site_data
    manifest, hyps, _, tr = setup
    metrics = _write(tmp_path, "r2.json", {"metrics": {"entity_recall": 0.5, "product_recall": float("nan")},
                                           "ci95": {"product_recall": [float("nan"), float("nan")]}, "by_template": {}})
    d = build_site_data(manifest, [Run("m1", "Model 1", hyps, metrics, wer_meaningful=True)], tr)
    out = tmp_path / "data.json"
    write_site_data(d, out)
    text = out.read_text(encoding="utf-8")
    assert "NaN" not in text
    loaded = json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert loaded["models"][0]["metrics"]["product_recall"] is None
