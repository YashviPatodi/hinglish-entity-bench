"""External-benchmark loaders, tested offline on generated tones (no network, no `datasets` needed)."""
import io
import json
import tarfile

import pytest

from hebench.data import Entity, Utterance, load_manifest
from hebench.external import parse_kaldi_segments, parse_kaldi_text, parse_wav_scp
from hebench.metrics import aggregate, score_utterance


def test_kaldi_parsers():
    assert parse_kaldi_text("u1 लिबर ऑफिस impress में\nu2\n") == {"u1": "लिबर ऑफिस impress में", "u2": ""}
    assert parse_kaldi_segments("u1 recA 0.50 2.25\nbad line\n") == {"u1": ("recA", 0.5, 2.25)}
    assert parse_wav_scp("recA /data/test/recA.wav\n") == {"recA": "/data/test/recA.wav"}


def test_all_entities_ok_ignores_unlabelled_utterances():
    plain = Utterance("x", "a.wav", "kuch bhi", "s", "", "test", [])
    labelled = Utterance("y", "b.wav", "nike", "s", "", "test", [Entity("brand", "Nike", ["nike"])])
    assert aggregate([score_utterance(plain, "kuch bhi")])["utterance_all_entities_ok"] != \
        aggregate([score_utterance(plain, "kuch bhi")])["utterance_all_entities_ok"]  # NaN, not 1.0
    agg = aggregate([score_utterance(plain, "kuch bhi"), score_utterance(labelled, "adidas")])
    assert agg["utterance_all_entities_ok"] == 0.0


np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")


def _tone(seconds, sr=16000):
    t = np.arange(int(seconds * sr)) / sr
    return (0.2 * np.sin(2 * np.pi * 300 * t)).astype("float32")


def _add(tar, name, data: bytes):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def test_build_mucs_cuts_segments(tmp_path):
    from hebench.external import build_mucs
    arc = tmp_path / "test.tar.gz"
    with tarfile.open(arc, "w:gz") as tar:
        for rec, secs in (("recA", 6), ("recB", 4)):
            buf = io.BytesIO()
            sf.write(buf, _tone(secs), 16000, format="WAV")
            _add(tar, f"test/{rec}.wav", buf.getvalue())
        _add(tar, "test/transcripts/segments",
             b"111_recA_0000 recA 0.0 2.0\n111_recA_0001 recA 2.5 5.5\n222_recB_0000 recB 1.0 3.0\n"
             b"333_recC_0000 recC 0.0 1.0\n")
        _add(tar, "test/transcripts/text",
             "111_recA_0000 यह एक tutorial है\n111_recA_0001 screen पर देखिए\n222_recB_0000 open करते हैं\n"
             "333_recC_0000 missing audio\n".encode("utf-8"))
    info = build_mucs(tmp_path / "out", archive=arc)
    items = load_manifest(tmp_path / "out" / "manifest.jsonl")
    assert [u.id for u in items] == ["111_recA_0000", "111_recA_0001", "222_recB_0000"]
    assert info["dropped_unusable"] == 1  # recC has no audio
    assert items[0].speaker == "111" and items[0].template == "recA" and items[0].split == "test"
    assert items[1].text == "screen पर देखिए"
    d = sf.info(str(tmp_path / "out" / "audio" / "111_recA_0001.wav"))
    assert d.samplerate == 16000 and abs(d.duration - 3.0) < 0.01
    assert not (tmp_path / "out" / "_raw").exists()  # long recordings removed
    assert json.loads((tmp_path / "out" / "source.json").read_text(encoding="utf-8"))["licence"] == "CC BY-SA 4.0"
    # seeded subset
    sub = build_mucs(tmp_path / "sub", archive=arc, limit=2, seed=1)
    assert sub["n_utterances"] == 2


def test_build_mucs_fails_loudly_on_unknown_layout(tmp_path):
    from hebench.external import build_mucs
    arc = tmp_path / "bad.tar.gz"
    with tarfile.open(arc, "w:gz") as tar:
        _add(tar, "test/readme.txt", b"hello")
    with pytest.raises(SystemExit, match="segments"):
        build_mucs(tmp_path / "out", archive=arc)


def test_rows_to_manifest_detects_columns_and_resamples(tmp_path):
    from hebench.external import rows_to_manifest
    buf = io.BytesIO()
    sf.write(buf, _tone(1.0, 8000), 8000, format="WAV")
    rows = [
        {"audio": {"bytes": buf.getvalue(), "path": "a.wav"}, "text": "नमस्ते दुनिया", "sp_id": "S1",
         "native_state": "Bihar", "verbatim": "ignored"},
        {"audio": {"array": _tone(0.5), "sampling_rate": 16000}, "text": "", "sp_id": "S2", "native_state": "UP"},
        {"audio": {"array": _tone(0.5), "sampling_rate": 16000}, "text": "दूसरा", "sp_id": "S3", "native_state": "UP"},
    ]
    info = rows_to_manifest(rows, tmp_path, "lahaja")
    assert info["columns"] == {"audio": "audio", "text": "text", "speaker": "sp_id", "group": "native_state"}
    assert info["skipped_empty_text"] == 1
    items = load_manifest(tmp_path / "manifest.jsonl")
    assert [(u.text, u.speaker, u.template) for u in items] == [("नमस्ते दुनिया", "S1", "Bihar"), ("दूसरा", "S3", "UP")]
    assert sf.info(str(tmp_path / items[0].audio)).samplerate == 16000


def test_rows_to_manifest_rejects_unknown_schema(tmp_path):
    from hebench.external import rows_to_manifest
    with pytest.raises(SystemExit, match="columns"):
        rows_to_manifest([{"wave": b"..", "label": "x"}], tmp_path, "x")
