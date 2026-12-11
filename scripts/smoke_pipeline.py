"""End-to-end SMOKE TEST of the audio pipeline on synthetic TTS clips.

    python scripts/smoke_pipeline.py [--model openai/whisper-tiny] [--n 16]

What it does (everything goes to data/smoke/ and results/smoke/, both git-ignored):
  gen_prompts -> TTS audio (offline OS voices) -> prepare_audio -> split -> evaluate (hi, en)
  -> finetune (1 epoch LoRA) -> evaluate with adapter -> report

!!! The numbers this prints are NOT results. Synthetic TTS of Hinglish read by an English voice
!!! says nothing about how Whisper handles real speakers. They only prove the code runs.

TTS backends: Windows SAPI (System.Speech, built in) or espeak-ng / espeak if installed.
No human voice is recorded, cloned or downloaded.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "data" / "smoke"
RESULTS = ROOT / "results" / "smoke"
BANNER = "SMOKE TEST ON SYNTHETIC TTS AUDIO - THESE NUMBERS ARE NOT RESULTS"


def run(*args: str) -> str:
    print("$ python -m", " ".join(args), flush=True)
    p = subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if p.returncode != 0:
        print(p.stdout)
        print(p.stderr)
        raise SystemExit(f"step failed: {' '.join(args)}")
    return p.stdout


def tts(text: str, dst: Path, voice_idx: int) -> None:
    """Write a synthetic WAV for `text` using an offline OS voice."""
    if platform.system() == "Windows":
        txt = dst.with_suffix(".txt")
        txt.write_text(text, encoding="utf-8")
        ps = (
            "Add-Type -AssemblyName System.Speech;"
            "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
            "$v=@($s.GetInstalledVoices() | Where-Object {$_.Enabled} | ForEach-Object {$_.VoiceInfo.Name});"
            f"$s.SelectVoice($v[{voice_idx} % $v.Count]);"
            f"$s.SetOutputToWaveFile('{dst}');"
            f"$s.Speak([IO.File]::ReadAllText('{txt}'));$s.Dispose()"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
        txt.unlink()
        return
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if not exe:
        raise SystemExit("no offline TTS found: install espeak-ng (Linux/Colab: apt-get install espeak-ng)")
    voices = ["en", "en-us", "en-gb", "hi"]
    subprocess.run([exe, "-v", voices[voice_idx % len(voices)], "-w", str(dst), text], check=True)


def _hyps(name: str) -> dict[str, str]:
    f = RESULTS / f"{name}.hyps.jsonl"
    return {d["id"]: d["hyp"] for d in map(json.loads, f.read_text(encoding="utf-8").splitlines()) if d}


def _devanagari_share(texts: list[str]) -> float:
    letters = [c for t in texts for c in t if c.isalpha()]
    return sum("\u0900" <= c <= "\u097f" for c in letters) / max(1, len(letters))


def _lora_b_norm(adapter: Path) -> float:
    from safetensors.torch import load_file
    w = load_file(str(adapter / "adapter_model.safetensors"))
    return sum(float(v.float().norm()) for k, v in w.items() if "lora_B" in k)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="openai/whisper-tiny")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--skip-finetune", action="store_true")
    args = ap.parse_args()

    print("=" * len(BANNER), BANNER, "=" * len(BANNER), sep="\n")
    if SMOKE.exists():
        shutil.rmtree(SMOKE)
    if RESULTS.exists():
        shutil.rmtree(RESULTS)
    raw = SMOKE / "raw"
    raw.mkdir(parents=True)

    speakers = "tts1,tts2,tts3,tts4"
    run("hebench.gen_prompts", "--n", str(args.n), "--speakers", speakers, "--out", str(SMOKE))
    manifest = SMOKE / "manifest.jsonl"
    rows = [json.loads(l) for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    spk_idx = {s: i for i, s in enumerate(speakers.split(","))}
    for r in rows:
        tts(r["text"], raw / f"{r['id']}.wav", spk_idx[r["speaker"]])
    print(f"synthesised {len(rows)} clips in {raw}")

    print(run("hebench.prepare_audio", "--raw", str(raw), "--manifest", str(manifest), "--out", str(SMOKE / "audio")))
    split = SMOKE / "manifest.split.jsonl"
    print(run("hebench.split", "--manifest", str(manifest), "--out", str(split), "--by", "speaker"))

    common = ["--manifest", str(split), "--audio-root", str(SMOKE), "--split", "test", "--out", str(RESULTS),
              "--n-boot", "200"]
    runs = []
    for lang in ("hi", "en"):
        name = f"smoke-base-{lang}"
        print(run("hebench.evaluate", *common, "--model", args.model, "--language", lang, "--name", name))
        runs.append(f"{name}={RESULTS / (name + '.hyps.jsonl')}")

    # behaviour checks: the language flag must actually reach generate().
    # (Script of the output is NOT a usable check here: an English TTS voice is detected as English
    # with p~1.0, so whisper-tiny writes Roman letters even when forced to <|hi|>.)
    from hebench.asr import WhisperTranscriber
    refs = {r["id"]: r["text"] for r in rows}
    hi, en = _hyps("smoke-base-hi"), _hyps("smoke-base-en")
    clip = str(SMOKE / "audio" / f"{next(iter(hi))}.wav")
    for lang in ("hi", "en"):
        toks = WhisperTranscriber(args.model, language=lang, device="cpu").prompt_tokens(clip)
        print(f"--language {lang}: decoder prompt {toks[:3]}")
        assert toks[1] == f"<|{lang}|>" and toks[2] == "<|transcribe|>", toks
    print(f"Devanagari share of letters: hi {_devanagari_share(list(hi.values())):.2f}, "
          f"en {_devanagari_share(list(en.values())):.2f} (informational)")
    for uid in list(en)[:4]:
        print(f"REF: {refs[uid]}\nHI : {hi[uid]}\nEN : {en[uid]}\n")

    if not args.skip_finetune:
        adapter = SMOKE / "runs" / "lora-en"
        print(run("hebench.finetune", "--manifest", str(split), "--audio-root", str(SMOKE), "--base", args.model,
                  "--language", "en", "--out", str(adapter), "--epochs", "2", "--batch-size", "4"))
        for f in ("adapter_config.json", "train_config.json"):
            assert (adapter / f).exists(), f"finetune did not write {f}"
        b = _lora_b_norm(adapter)
        print(f"sum of LoRA B norms: {b:.4f}")
        assert b > 0, "LoRA B weights are all zero: the adapter was never trained"
        name = "smoke-lora-en"
        print(run("hebench.evaluate", *common, "--model", args.model, "--adapter", str(adapter), "--language", "en",
                  "--name", name))
        runs.append(f"{name}={RESULTS / (name + '.hyps.jsonl')}")

    rep = ["hebench.report", "--manifest", str(split), "--split", "test", "--out", str(RESULTS / "REPORT.md"),
           "--n-boot", "200"]
    for r in runs:
        rep += ["--run", r]
    run(*rep)
    for r in runs:
        res = json.loads((RESULTS / (r.split("=")[0] + ".json")).read_text(encoding="utf-8"))
        assert res["n_utterances"] > 0 and "entity_recall" in res["metrics"]
    print(f"\nsmoke pipeline OK -> {RESULTS}")
    print(BANNER)


if __name__ == "__main__":
    main()
