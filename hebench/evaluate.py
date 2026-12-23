"""Evaluate a Whisper model (or saved hypotheses) on a manifest split.

Examples:
  python -m hebench.evaluate --manifest data/manifest.jsonl --audio-root data --split test \
      --model openai/whisper-small --language en --name base-small-en --out results
  python -m hebench.evaluate --manifest data/manifest.jsonl --split test \
      --hyps results/base-small-en.hyps.jsonl --name rescored --out results
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

from .asr import ReplayTranscriber
from .data import apply_lexicon, load_lexicon, load_manifest, validate
from .metrics import CLUSTERS, aggregate, bootstrap_ci, breakdown, score_utterance


def _git_commit() -> str | None:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def run_eval(items, transcriber, audio_root: str = ".", checkpoint: Path | None = None) -> tuple[list, list[str]]:
    paths = [str(Path(audio_root) / u.audio) for u in items]
    if checkpoint is not None:
        hyps = transcriber.transcribe(paths, ids=[u.id for u in items], checkpoint=checkpoint)
    else:
        hyps = transcriber.transcribe(paths)
    return [score_utterance(u, h) for u, h in zip(items, hyps)], hyps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--audio-root", default=".")
    ap.add_argument("--split", default="test", choices=["train", "dev", "test"])
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--adapter", default=None, help="LoRA adapter directory")
    ap.add_argument("--language", default=None, help="hi | en | (omit for auto)")
    ap.add_argument("--hyps", default=None, help="score saved hypotheses instead of running a model")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16"],
                    help="model precision; auto = float16 on GPU, float32 on CPU")
    ap.add_argument("--generation-config", default=None,
                    help="take Whisper's generation config from this base model (for fine-tunes whose own is outdated)")
    ap.add_argument("--cluster", default="none", choices=CLUSTERS,
                    help="bootstrap unit: utterances (none) or whole speakers / templates (recordings for MUCS)")
    ap.add_argument("--lexicon", default="data/lexicon.json",
                    help="current alias lists, merged into the manifest's aliases before scoring")
    args = ap.parse_args()

    all_items = load_manifest(args.manifest)
    lexicon, lexicon_sha = load_lexicon(args.lexicon)
    if lexicon:
        apply_lexicon(all_items, lexicon)
    items = [u for u in all_items if u.split == args.split]
    if not items:
        raise SystemExit(f"no utterances in split {args.split!r}; run hebench.split first")
    # leakage checks need the WHOLE manifest; audio existence only matters for the evaluated split
    errors, warnings = validate(all_items)
    if args.hyps is None:
        errors += validate(items, args.audio_root, check_audio=True)[0]
    if errors:
        raise SystemExit("manifest errors:\n" + "\n".join(dict.fromkeys(errors).keys()))

    if args.hyps:
        transcriber = ReplayTranscriber(args.hyps, [u.id for u in items])
    else:
        from .asr import WhisperTranscriber
        transcriber = WhisperTranscriber(args.model, args.adapter, args.language,
                                         batch_size=args.batch_size, dtype=args.dtype,
                                         generation_config=args.generation_config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # model runs stream every transcript to disk as it is produced (resumable); point --out at
    # persistent storage (e.g. mounted Google Drive) so nothing lives only on the GPU machine
    partial = None if args.hyps else out / f"{args.name}.hyps.partial.jsonl"
    scores, hyps = run_eval(items, transcriber, args.audio_root, checkpoint=partial)

    with open(out / f"{args.name}.hyps.jsonl", "w", encoding="utf-8") as f:
        for u, h in zip(items, hyps):
            f.write(json.dumps({"id": u.id, "hyp": h}, ensure_ascii=False) + "\n")
    if partial is not None:
        partial.unlink(missing_ok=True)
    result = {
        "name": args.name, "split": args.split, "n_utterances": len(items),
        "model": args.model, "adapter": args.adapter, "language": args.language,
        "manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        "lexicon": args.lexicon if lexicon else None, "lexicon_sha256": lexicon_sha,
        "date": dt.date.today().isoformat(),
        "code_commit": _git_commit(),
        "dtype": None if args.hyps else transcriber.dtype,
        "generation_config": None if args.hyps else transcriber.generation_config,
        "batch_size": None if args.hyps else args.batch_size,
        "rescored_from": args.hyps,
        "metrics": aggregate(scores),
        "bootstrap_cluster": args.cluster,
        "ci95": {k: list(v) for k, v in bootstrap_ci(scores, args.n_boot, cluster=args.cluster).items()},
        "by_template": breakdown(scores, "template"),
        "by_speaker": breakdown(scores, "speaker"),
        "warnings": warnings,
    }
    (out / f"{args.name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for k, v in result["metrics"].items():
        lo, hi = result["ci95"].get(k, (float("nan"),) * 2)
        print(f"{k:28s} {v:.3f}   95% CI [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main()
