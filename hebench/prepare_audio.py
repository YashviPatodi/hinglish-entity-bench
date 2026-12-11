"""Convert raw recordings to 16 kHz mono WAV named <id>.wav and sanity-check them.

  python -m hebench.prepare_audio --raw raw_recordings --manifest data/manifest.jsonl --out data/audio

Raw files must be named <id>.<ext> (m4a, mp3, wav, ogg, opus, aac, flac). Requires ffmpeg and soundfile.
Reports: missing clips, files that fail to decode, odd durations, near-silent clips, raw files whose
name matches no manifest id (typos), and ids with more than one raw file. Exits non-zero if any clip
failed to decode or a raw id is ambiguous, so nothing downstream runs on a half-converted set.
"""
from __future__ import annotations

import argparse
import subprocess
from collections import defaultdict
from pathlib import Path

from .data import load_manifest

MIN_S, MAX_S = 0.8, 20.0
SILENT_PEAK = 0.01  # peak amplitude below this (on a -1..1 scale) means the clip is ~silent
AUDIO_EXT = {".m4a", ".mp3", ".wav", ".ogg", ".opus", ".aac", ".flac", ".webm", ".3gp", ".amr"}


def prepare(raw_dir: str | Path, manifest: str | Path, out_dir: str | Path) -> dict:
    import numpy as np
    import soundfile as sf

    by_id: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(Path(raw_dir).iterdir()):
        if p.is_file() and p.suffix.lower() in AUDIO_EXT:
            by_id[p.stem].append(p)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ids = [u.id for u in load_manifest(manifest)]
    report = {"done": 0, "missing": [], "failed": [], "odd_duration": [], "silent": [],
              "unknown_files": sorted(str(p.name) for i, ps in by_id.items() if i not in set(ids) for p in ps),
              "ambiguous": sorted(i for i, ps in by_id.items() if len(ps) > 1)}
    for uid in ids:
        srcs = by_id.get(uid)
        if not srcs:
            report["missing"].append(uid)
            continue
        if len(srcs) > 1:
            continue  # reported as ambiguous; do not guess which take is right
        dst = out / f"{uid}.wav"
        p = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(srcs[0]), "-ac", "1", "-ar", "16000",
                            str(dst)], capture_output=True, text=True)
        if p.returncode != 0 or not dst.exists():
            report["failed"].append((uid, (p.stderr or "").strip().splitlines()[-1:] or ["unknown error"]))
            dst.unlink(missing_ok=True)
            continue
        audio, sr = sf.read(str(dst), dtype="float32")
        dur = len(audio) / sr
        if not (MIN_S <= dur <= MAX_S):
            report["odd_duration"].append((uid, round(dur, 2)))
        if audio.size == 0 or float(np.abs(audio).max()) < SILENT_PEAK:
            report["silent"].append(uid)
        report["done"] += 1
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    r = prepare(args.raw, args.manifest, args.out)
    print(f"converted {r['done']}; missing {len(r['missing'])}; failed {len(r['failed'])}; "
          f"odd duration {len(r['odd_duration'])}; near-silent {len(r['silent'])}; "
          f"unknown files {len(r['unknown_files'])}; ambiguous ids {len(r['ambiguous'])}")
    labels = {"missing": "missing ids", "failed": "could not decode", "odd_duration": "check duration (id, s)",
              "silent": "near-silent", "unknown_files": "raw files matching no manifest id",
              "ambiguous": "ids with several raw files (keep one)"}
    for k, label in labels.items():
        if r[k]:
            print(f"{label} (first 20):", r[k][:20])
    raise SystemExit(1 if r["failed"] or r["ambiguous"] else 0)


if __name__ == "__main__":
    main()
