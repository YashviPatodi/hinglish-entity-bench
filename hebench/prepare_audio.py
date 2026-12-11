"""Convert raw recordings to 16 kHz mono WAV named <id>.wav and sanity-check them.

  python -m hebench.prepare_audio --raw raw_recordings --manifest data/manifest.jsonl --out data/audio

Raw files must be named <id>.<ext> (m4a, mp3, wav, ogg). Requires ffmpeg and the soundfile package.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from .data import load_manifest

MIN_S, MAX_S = 0.8, 20.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import soundfile as sf

    raw = {p.stem: p for p in Path(args.raw).iterdir() if p.is_file()}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    missing, bad, done = [], [], 0
    for u in load_manifest(args.manifest):
        src = raw.get(u.id)
        if src is None:
            missing.append(u.id)
            continue
        dst = out / f"{u.id}.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", "16000", str(dst)],
                       check=True)
        info = sf.info(str(dst))
        if not (MIN_S <= info.duration <= MAX_S):
            bad.append((u.id, round(info.duration, 2)))
        done += 1
    print(f"converted {done}; missing {len(missing)}; odd duration {len(bad)}")
    if missing:
        print("missing ids (first 20):", missing[:20])
    if bad:
        print("check these (id, seconds):", bad[:20])


if __name__ == "__main__":
    main()
