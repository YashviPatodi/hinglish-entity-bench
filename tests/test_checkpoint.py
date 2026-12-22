"""Resumable transcription: every transcript is flushed to the checkpoint as produced, and a rerun
skips clips already there (Colab runtimes can vanish mid-run)."""
import json

import pytest

sf = pytest.importorskip("soundfile")
np = pytest.importorskip("numpy")

from hebench.asr import WhisperTranscriber  # noqa: E402


class FakePipe:
    def __init__(self):
        self.seen = []

    def __call__(self, paths, batch_size, generate_kwargs):
        for p in paths:
            self.seen.append(p)
            yield {"text": f" hyp-{p.rsplit('/', 1)[-1]} "}


def _transcriber():
    t = WhisperTranscriber.__new__(WhisperTranscriber)  # skip model loading
    t.pipe, t.language, t.batch_size = FakePipe(), "hi", 4
    return t


def _clips(tmp_path, n=5):
    paths = []
    for i in range(n):
        p = tmp_path / f"c{i}.wav"
        sf.write(p, np.zeros(16000 * (i + 1), dtype="float32"), 16000)
        paths.append(p.as_posix())
    return paths, [f"id{i}" for i in range(n)]


def test_checkpoint_written_and_resumed(tmp_path):
    paths, ids = _clips(tmp_path)
    full = _transcriber().transcribe(paths, progress_every=0)

    ck = tmp_path / "run.hyps.partial.jsonl"
    # simulate a run that died after two clips, mid-way through writing a third line
    ck.write_text(json.dumps({"id": "id3", "hyp": "hyp-c3.wav"}) + "\n"
                  + json.dumps({"id": "id0", "hyp": "hyp-c0.wav"}) + "\n" + '{"id": "id1", "hy',
                  encoding="utf-8")
    t = _transcriber()
    resumed = t.transcribe(paths, progress_every=0, ids=ids, checkpoint=ck)
    assert resumed == full
    assert sorted(p.rsplit("/", 1)[-1] for p in t.pipe.seen) == ["c1.wav", "c2.wav", "c4.wav"]
    raw = ck.read_text(encoding="utf-8").splitlines()
    assert raw[2] == '{"id": "id1", "hy'  # the cut-off line is left alone ...
    new = [json.loads(x) for x in raw[3:]]  # ... and every new transcript is a whole line
    assert sorted(d["id"] for d in new) == ["id1", "id2", "id4"]

    t2 = _transcriber()  # everything done: nothing re-run
    assert t2.transcribe(paths, progress_every=0, ids=ids, checkpoint=ck) == full
    assert t2.pipe.seen == []


def test_checkpoint_needs_ids(tmp_path):
    paths, _ = _clips(tmp_path, 2)
    with pytest.raises(ValueError):
        _transcriber().transcribe(paths, checkpoint=tmp_path / "x.jsonl")
