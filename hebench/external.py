"""Build EXTERNAL benchmark manifests from public datasets (meant for Colab, not a laptop).

  python -m hebench.external mucs104 --out data/external/mucs104 [--limit 1000]
  python -m hebench.external lahaja  --out data/external/lahaja  [--limit 1000]

Both produce <out>/manifest.jsonl (split "test", no entities) + <out>/audio/*.wav (16 kHz mono)
+ <out>/source.json (where the data came from, licence, columns used, sample size, seed).
Evaluate them with hebench.evaluate like any manifest; only WER is meaningful (no entity labels).

Datasets
- mucs104: MUCS 2021 sub-task 2 Hindi-English TEST set, OpenSLR-104, CC BY-SA 4.0
  (https://openslr.org/104/). Real code-switched speech from spoken technical tutorials; transcripts
  are mixed script (Hindi in Devanagari, English words in Roman). The archive (~443 MB) holds long
  recordings plus Kaldi `segments` / `text` files; this script cuts them into utterances.
- lahaja: AI4Bharat Lahaja, Hindi read + extempore speech from 132 speakers in 83 districts
  (https://huggingface.co/datasets/ai4bharat/Lahaja, card states CC BY 4.0). Gated: accept the terms
  on Hugging Face and log in (`huggingface-cli login` or HF_TOKEN) first. Streamed, never fully downloaded.

Never commit the audio these write (data/external/ is git-ignored).
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import random
import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import Iterable

from .data import Utterance, save_manifest

SR = 16000
MAX_SECONDS = 30.0  # Whisper short-form decoding handles at most 30 s per clip
MUCS_URLS = [
    "https://openslr.trmal.net/resources/104/Hindi-English_test.tar.gz",
    "https://openslr.elda.org/resources/104/Hindi-English_test.tar.gz",
    "https://openslr.magicdatatech.com/resources/104/Hindi-English_test.tar.gz",
]
LAHAJA_ID = "ai4bharat/Lahaja"
TEXT_KEYS = ("text", "normalized", "transcription", "transcript", "sentence", "verbatim")
SPEAKER_KEYS = ("sp_id", "speaker_id", "speaker", "client_id")
GROUP_KEYS = ("native_state", "state", "native_district", "district")


# ---------------------------------------------------------------- helpers

def _write_wav(path: Path, audio, sr: int) -> float:
    import numpy as np
    import soundfile as sf
    audio = np.asarray(audio, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    sf.write(str(path), audio, SR, subtype="PCM_16")
    return len(audio) / SR


def _sample(ids: list[str], limit: int | None, seed: int) -> list[str]:
    if not limit or limit >= len(ids):
        return ids
    return sorted(random.Random(seed).sample(ids, limit))


def _write_source(out: Path, info: dict) -> None:
    info = {**info, "date": dt.date.today().isoformat()}
    (out / "source.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------- MUCS 2021 / OpenSLR-104

def parse_kaldi_text(content: str) -> dict[str, str]:
    """Kaldi `text`: '<utt-id> <transcript...>' per line."""
    out = {}
    for line in content.splitlines():
        parts = line.strip().split(maxsplit=1)
        if parts:
            out[parts[0]] = parts[1] if len(parts) > 1 else ""
    return out


def parse_kaldi_segments(content: str) -> dict[str, tuple[str, float, float]]:
    """Kaldi `segments`: '<utt-id> <recording-id> <start-s> <end-s>' per line."""
    out = {}
    for line in content.splitlines():
        parts = line.split()
        if len(parts) >= 4:
            out[parts[0]] = (parts[1], float(parts[2]), float(parts[3]))
    return out


def parse_wav_scp(content: str) -> dict[str, str]:
    """Kaldi `wav.scp`: '<recording-id> <path>' (only plain paths are supported, not pipes)."""
    out = {}
    for line in content.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            out[parts[0]] = parts[1].strip()
    return out


def _download(urls: list[str], dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for url in urls:
        try:
            print("downloading", url)
            with urllib.request.urlopen(url, timeout=60) as r, open(dst, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            return url
        except OSError as exc:  # try the next mirror
            last = exc
            dst.unlink(missing_ok=True)
    raise SystemExit(f"could not download MUCS test archive from any mirror: {last}")


def build_mucs(out: str | Path, archive: str | Path | None = None, limit: int | None = None,
               seed: int = 13, keep_raw: bool = False) -> dict:
    import soundfile as sf

    out = Path(out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    source_url = None
    if archive is None:
        archive = out / "_download" / "Hindi-English_test.tar.gz"
        if not Path(archive).exists():
            source_url = _download(MUCS_URLS, Path(archive))
    raw = out / "_raw"
    raw.mkdir(exist_ok=True)

    kaldi: dict[str, str] = {}
    wavs: dict[str, Path] = {}
    others: list[str] = []
    with tarfile.open(archive, "r:*") as tar:
        for m in tar:
            if not m.isfile():
                continue
            name = Path(m.name).name
            if name in ("segments", "text", "wav.scp"):
                f = tar.extractfile(m)
                kaldi[name] = f.read().decode("utf-8")
            elif name.lower().endswith(".wav"):
                dst = raw / name
                with tar.extractfile(m) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f, length=1 << 20)
                wavs[Path(name).stem] = dst
            else:
                others.append(m.name)
    missing = [k for k in ("segments", "text") if k not in kaldi]
    if missing:
        raise SystemExit(f"archive has no Kaldi {missing} file; non-wav members were: {others[:30]}")

    segments = parse_kaldi_segments(kaldi["segments"])
    texts = parse_kaldi_text(kaldi["text"])
    scp = parse_wav_scp(kaldi.get("wav.scp", ""))

    def rec_path(rec: str) -> Path | None:
        if rec in scp and Path(scp[rec]).stem in wavs:
            return wavs[Path(scp[rec]).stem]
        return wavs.get(rec)

    usable = sorted(u for u in segments if u in texts and texts[u].strip() and rec_path(segments[u][0]))
    too_long = [u for u in usable if segments[u][2] - segments[u][1] > MAX_SECONDS]
    usable = [u for u in usable if u not in set(too_long)]
    if not usable:
        recs = sorted({r for r, _, _ in segments.values()})[:5]
        raise SystemExit(f"no segment matched a transcript and a wav file; recording ids look like {recs}, "
                         f"wav files like {sorted(wavs)[:5]}, wav.scp entries: {len(scp)}")
    dropped = len(segments) - len(usable) - len(too_long)
    chosen = _sample(usable, limit, seed)

    by_rec: dict[str, list[str]] = {}
    for u in chosen:
        by_rec.setdefault(segments[u][0], []).append(u)
    items: list[Utterance] = []
    hours = 0.0
    for rec, utts in sorted(by_rec.items()):
        audio, sr = sf.read(str(rec_path(rec)), dtype="float32")
        for u in utts:
            _, start, end = segments[u]
            clip = audio[int(start * sr):int(end * sr)]
            if len(clip) == 0:
                continue
            hours += _write_wav(out / "audio" / f"{u}.wav", clip, sr) / 3600
            speaker = u.split("_")[0] if "_" in u else rec
            items.append(Utterance(u, f"audio/{u}.wav", texts[u], speaker, rec, "test", []))
    save_manifest(items, out / "manifest.jsonl")
    if not keep_raw:
        shutil.rmtree(raw, ignore_errors=True)
    info = {"dataset": "MUCS 2021 sub-task 2, Hindi-English test (OpenSLR-104)",
            "url": "https://openslr.org/104/", "downloaded_from": source_url, "licence": "CC BY-SA 4.0",
            "n_utterances": len(items), "n_available": len(usable), "dropped_unusable": dropped,
            "dropped_over_30s": len(too_long),
            "hours": round(hours, 3), "limit": limit, "seed": seed,
            "speaker_field": "utterance-id prefix", "template_field": "recording id",
            "note": "mixed-script references (Devanagari Hindi + Roman English); WER is script-sensitive"}
    _write_source(out, info)
    return info


# ---------------------------------------------------------------- generic HF rows / Lahaja

def _pick(keys: Iterable[str], candidates: Iterable[str]) -> str | None:
    keys = list(keys)
    return next((c for c in candidates if c in keys), None)


def _audio_column(row: dict) -> str | None:
    for k, v in row.items():
        if isinstance(v, dict) and ({"bytes", "path"} & set(v) or {"array", "sampling_rate"} <= set(v)):
            return k
    return None


def _decode(value: dict):
    """Audio value from `datasets` with decode=False ({'bytes', 'path'}) or decoded ({'array', 'sampling_rate'})."""
    if "array" in value and value.get("array") is not None:
        return value["array"], int(value["sampling_rate"])
    import soundfile as sf
    data = value.get("bytes")
    if data is None and value.get("path"):
        data = Path(value["path"]).read_bytes()
    try:
        return sf.read(io.BytesIO(data), dtype="float32")
    except RuntimeError:  # e.g. mp3 on an old libsndfile
        import librosa
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=Path(value.get("path") or "x.mp3").suffix) as t:
            t.write(data)
            t.flush()
            audio, sr = librosa.load(t.name, sr=None, mono=True)
        return audio, sr


def rows_to_manifest(rows: Iterable[dict], out: str | Path, prefix: str, limit: int | None = None) -> dict:
    """Write audio + manifest from dataset rows. Columns are detected and recorded in the result."""
    out = Path(out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    items: list[Utterance] = []
    cols: dict[str, str | None] = {}
    hours = 0.0
    skipped = 0
    too_long = 0
    for i, row in enumerate(rows):
        if limit and len(items) >= limit:
            break
        if not cols:
            cols = {"audio": _audio_column(row), "text": _pick(row, TEXT_KEYS),
                    "speaker": _pick(row, SPEAKER_KEYS), "group": _pick(row, GROUP_KEYS)}
            if not cols["audio"] or not cols["text"]:
                raise SystemExit(f"could not find audio/text columns; row keys are {sorted(row)}")
            print("using columns:", cols)
        text = str(row.get(cols["text"]) or "").strip()
        if not text:
            skipped += 1
            continue
        uid = f"{prefix}{i:06d}"
        audio, sr = _decode(row[cols["audio"]])
        if len(audio) / sr > MAX_SECONDS:
            too_long += 1
            continue
        hours += _write_wav(out / "audio" / f"{uid}.wav", audio, sr) / 3600
        speaker = str(row.get(cols["speaker"]) or "") if cols["speaker"] else ""
        group = str(row.get(cols["group"]) or "") if cols["group"] else ""
        items.append(Utterance(uid, f"audio/{uid}.wav", text, speaker, group, "test", []))
    save_manifest(items, out / "manifest.jsonl")
    return {"n_utterances": len(items), "skipped_empty_text": skipped, "skipped_over_30s": too_long,
            "hours": round(hours, 3),
            "columns": cols}


def build_lahaja(out: str | Path, limit: int | None = None, seed: int = 13) -> dict:
    from datasets import Audio, load_dataset

    ds = load_dataset(LAHAJA_ID, split="test", streaming=True)
    feats = ds.features or {}
    acol = next((k for k, f in feats.items() if isinstance(f, Audio)), None)
    if acol is None:
        raise SystemExit(f"no Audio column in {LAHAJA_ID} features: {feats}")
    if acol:
        ds = ds.cast_column(acol, Audio(decode=False))  # decode ourselves; avoids torchcodec/ffmpeg issues
    if limit:
        ds = ds.shuffle(seed=seed, buffer_size=2000)  # approximate random subset while streaming
    info = rows_to_manifest(ds, out, "lahaja", limit)
    info = {"dataset": "AI4Bharat Lahaja (test)", "url": f"https://huggingface.co/datasets/{LAHAJA_ID}",
            "licence": "CC BY 4.0 (as stated in the dataset card body; the HF sidebar tag differs - check)",
            "limit": limit, "seed": seed, "template_field": "speaker's native state (for breakdowns)",
            "note": "Hindi references in Devanagari; compare WER for --language hi only", **info}
    _write_source(Path(out), info)
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["mucs104", "lahaja"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="random subset of N utterances (seeded)")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--archive", default=None, help="mucs104: use an already downloaded test .tar.gz")
    ap.add_argument("--keep-raw", action="store_true", help="mucs104: keep the long recordings")
    args = ap.parse_args()
    if args.dataset == "mucs104":
        info = build_mucs(args.out, args.archive, args.limit, args.seed, args.keep_raw)
    else:
        info = build_lahaja(args.out, args.limit, args.seed)
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
