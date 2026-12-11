"""prepare_audio on generated tones (no voices). Skipped without ffmpeg / soundfile / numpy."""
import shutil

import pytest

np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")
if not shutil.which("ffmpeg"):
    pytest.skip("ffmpeg not installed", allow_module_level=True)

from hebench.data import Utterance, save_manifest  # noqa: E402
from hebench.prepare_audio import prepare  # noqa: E402


def test_prepare_reports_every_problem(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    t = np.linspace(0, 2, 2 * 44100, endpoint=False)
    tone = (0.3 * np.sin(2 * np.pi * 220 * t)).astype("float32")
    sf.write(raw / "u1.wav", np.stack([tone, tone], 1), 44100)  # stereo 44.1k, fine
    sf.write(raw / "u2.wav", np.zeros(44100 * 2, dtype="float32"), 44100)  # silent
    sf.write(raw / "u3.wav", tone[:4410], 44100)  # 0.1 s, too short
    (raw / "u4.m4a").write_bytes(b"not audio")  # corrupt
    sf.write(raw / "u5.wav", tone, 44100)
    sf.write(raw / "u5.flac", tone, 44100)  # two takes for one id
    sf.write(raw / "u99.wav", tone, 44100)  # typo / not in manifest
    (raw / "notes.txt").write_text("ignore me")
    items = [Utterance(f"u{i}", f"audio/u{i}.wav", "x", "s", "t", "unassigned", []) for i in range(1, 7)]
    save_manifest(items, tmp_path / "m.jsonl")

    r = prepare(raw, tmp_path / "m.jsonl", tmp_path / "audio")

    assert r["done"] == 3  # u1, u2, u3 converted
    info = sf.info(str(tmp_path / "audio" / "u1.wav"))
    assert info.samplerate == 16000 and info.channels == 1
    assert r["silent"] == ["u2"]
    assert [i for i, _ in r["odd_duration"]] == ["u3"]
    assert [i for i, _ in r["failed"]] == ["u4"]
    assert r["ambiguous"] == ["u5"]
    assert r["missing"] == ["u6"]
    assert r["unknown_files"] == ["u99.wav"]
