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

    def transcribe(self, audio_paths: list[str]) -> list[str]:
        gen = {"task": "transcribe"}
        if self.language:
            gen["language"] = self.language
        out = self.pipe(audio_paths, batch_size=self.batch_size, generate_kwargs=gen)
        return [o["text"].strip() for o in out]
