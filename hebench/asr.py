"""Transcriber backends. Heavy dependencies are imported lazily so the metrics code and tests run anywhere."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol


class Transcriber(Protocol):
    def transcribe(self, audio_paths: list[str]) -> list[str]: ...


class ReplayTranscriber:
    """Reads precomputed hypotheses (JSONL with id/hyp). Used for CI and for re-scoring saved runs."""

    def __init__(self, hyps_path: str | Path, ids: list[str]):
        self.table = {}
        with open(hyps_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    self.table[d["id"]] = d["hyp"]
        self.ids = ids

    def transcribe(self, audio_paths: list[str]) -> list[str]:
        missing = [i for i in self.ids if i not in self.table]
        if missing:
            raise ValueError(f"{len(missing)} utterance ids have no saved hypothesis, e.g. {missing[:5]}; "
                             "were these hypotheses produced from a different manifest or split?")
        return [self.table[i] for i in self.ids]


class WhisperTranscriber:
    """Hugging Face Whisper, optionally with a LoRA adapter merged in.

    language: "hi" (Whisper writes Devanagari), "en" (usually Roman letters), or None (auto-detect).
    """

    def __init__(self, model: str = "openai/whisper-small", adapter: str | None = None,
                 language: str | None = None, device: str | None = None, batch_size: int = 8):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline

        self.language = language
        self.batch_size = batch_size
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        proc = WhisperProcessor.from_pretrained(model)
        net = WhisperForConditionalGeneration.from_pretrained(model)
        if adapter:
            from peft import PeftModel
            net = PeftModel.from_pretrained(net, adapter).merge_and_unload()
        self.pipe = pipeline(
            "automatic-speech-recognition", model=net, tokenizer=proc.tokenizer,
            feature_extractor=proc.feature_extractor, device=device,
        )

    def generate_kwargs(self) -> dict:
        gen = {"task": "transcribe"}
        if self.language:
            gen["language"] = self.language
        return gen

    def prompt_tokens(self, audio_path: str) -> list[str]:
        """Decoder prompt actually used for one clip (for checking the language flag)."""
        import librosa
        audio, _ = librosa.load(audio_path, sr=16000, mono=True)
        feats = self.pipe.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features
        model = self.pipe.model
        seq = model.generate(feats.to(model.device, model.dtype), **self.generate_kwargs(), max_new_tokens=4,
                             return_dict_in_generate=True).sequences
        return self.pipe.tokenizer.convert_ids_to_tokens(seq[0][:4].tolist())

    def transcribe(self, audio_paths: list[str], progress_every: int = 100) -> list[str]:
        """Transcribe in order; prints progress so long runs are not silent."""
        n = len(audio_paths)
        texts: list[str] = []
        stream = self.pipe((p for p in audio_paths), batch_size=self.batch_size,
                           generate_kwargs=self.generate_kwargs())
        for i, o in enumerate(stream, 1):
            texts.append(o["text"].strip())
            if progress_every and (i % progress_every == 0 or i == n):
                print(f"transcribed {i}/{n}", flush=True)
        if len(texts) != n:
            raise RuntimeError(f"pipeline returned {len(texts)} transcripts for {n} clips")
        return texts
