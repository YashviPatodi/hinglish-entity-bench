"""Lahaja-shopping selection and automatic entity labelling (reference text only)."""
from hebench.data import Utterance
from hebench.lahaja_shopping import assign_dev_test, is_selected, label_entities, select_rows
from hebench.metrics import score_utterance


def _types(ents):
    return sorted((e.type, e.value if e.value is not None else e.canonical) for e in ents)


def test_price_qty_brand_labels():
    text = "मुझे दो किलो अमूल घी और नौ सौ रुपये का डव साबुन चाहिए"
    norm = "मुझे दो किलो अमूल घी और नौ सौ रुपये का डव [Dove] साबुन चाहिए"
    ents = label_entities(text, norm)
    assert _types(ents) == [("brand", "amul"), ("brand", "dove"), ("price", 900), ("qty", 2)]
    dove = next(e for e in ents if e.canonical == "dove")
    assert "डव" in dove.aliases and "dove" in dove.aliases


def test_multiword_gloss_brand():
    norm = "कृपया गूगल [Google] पे [Pay] से पाँच सौ रुपये भेजो"
    ents = label_entities("कृपया गूगल पे से पाँच सौ रुपये भेजो", norm)
    gp = next(e for e in ents if e.type == "brand")
    assert gp.canonical == "google pay"
    assert {"गूगल पे", "google pay", "googlepay"} <= set(gp.aliases)


def test_selection_needs_commerce_word_and_entity():
    assert not is_selected("मोदी अपने दैनिक जीवन में क्या करते हैं", [])
    # an entity but no commerce word (a year) is not selected
    ents = label_entities("किम ने उन्नीस सौ तिरानवे में संन्यास लिया")
    assert ents == [] and not is_selected("किम ने उन्नीस सौ तिरानवे में संन्यास लिया", ents)
    rows = [{"text": "मैं नौ सौ रुपये की चाय ख़रीदना चाहता हूँ", "normalized": ""},
            {"text": "मीडिया प्लेयर खोलें", "normalized": "मीडिया [Media] प्लेयर [Player] खोलें"}]
    picked = list(select_rows(rows))
    assert len(picked) == 1 and _types(picked[0][1]) == [("price", 900)]


def test_scoring_accepts_devanagari_or_roman_brand():
    text = "डव साबुन ख़रीदना है"
    ents = label_entities(text, "डव [Dove] साबुन ख़रीदना है")
    u = Utterance("u1", "a.wav", text, "s1", "Marathi", "test", ents)
    assert score_utterance(u, "डव साबुन खरीदना है").hits["brand"] == 1
    assert score_utterance(u, "I want to buy Dove soap").hits["brand"] == 1
    assert score_utterance(u, "डोव साबुन").hits["brand"] == 0  # a real misspelling still fails


def test_dev_test_split_is_speaker_disjoint_without_shared_text():
    # sentences 0-4 are read by everyone; the rest are unique to one speaker
    items = [Utterance(f"u{i}", "a.wav", f"वाक्य {i if i >= 20 else i % 5} रुपये", f"s{i % 10}", "L", "test", [])
             for i in range(40)]
    info = assign_dev_test(items, dev_fraction=0.2, seed=1)
    dev = {u.speaker for u in items if u.split == "dev"}
    test = {u.speaker for u in items if u.split == "test"}
    assert dev and test and not dev & test
    assert info["dev_dropped_shared_text"] > 0
    from hebench.normalize import normalize_text
    assert not ({normalize_text(u.text) for u in items if u.split == "dev"}
                & {normalize_text(u.text) for u in items if u.split == "test"})


def test_build_ids_unique_even_when_fname_repeats(tmp_path):
    np = __import__("pytest").importorskip("numpy")
    sf = __import__("pytest").importorskip("soundfile")
    import io

    from hebench.data import load_manifest
    from hebench.lahaja_shopping import build

    def wav():
        b = io.BytesIO()
        sf.write(b, np.zeros(16000, dtype="float32"), 16000, format="WAV")
        return {"bytes": b.getvalue(), "path": "x.wav"}

    rows = [{"audio_filepath": wav(), "text": f"मुझे {w} सौ रुपये का सामान ख़रीदना है", "normalized": "",
             "fname": "same", "sp_id": f"s{i % 5}", "native_language": "Marathi"}
            for i, w in enumerate(["दो", "तीन", "चार", "पांच", "छह", "सात", "आठ", "नौ", "दस", "एक"])]
    info = build(tmp_path, rows=rows, seed=1)
    ids = [u.id for u in load_manifest(tmp_path / "manifest.jsonl")]
    assert len(ids) == len(set(ids)) == info["n_utterances"] == 10
