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
                 language: str | None = None, device: str | None = None, batch_size: int = 16,
                 dtype: str = "auto", generation_config: str | None = None):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline

        self.language = language
        self.batch_size = batch_size
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype == "auto":
            dtype = "float16" if device.startswith("cuda") else "float32"
        self.dtype = dtype
        proc = WhisperProcessor.from_pretrained(model)
        if proc.tokenizer.pad_token is None:
            # some fine-tunes ship a tokenizer without a pad token, which blocks batching;
            # stock Whisper pads with <|endoftext|>, so use the same
            proc.tokenizer.pad_token = proc.tokenizer.eos_token
        net = WhisperForConditionalGeneration.from_pretrained(model)
        self.generation_config = generation_config
        if generation_config:
            # Some community fine-tunes ship a pre-2023 generation config without lang_to_id/task_to_id,
            # so `language=` cannot be set. Borrow the config of the base model the fine-tune was made
            # from (same tokenizer, so the token ids are identical); weights are untouched.
            from transformers import GenerationConfig
            net.generation_config = GenerationConfig.from_pretrained(generation_config)
        if adapter:
            from peft import PeftModel
            net = PeftModel.from_pretrained(net, adapter).merge_and_unload()
        net = net.to(getattr(torch, dtype))  # merge in fp32 first, then cast; the pipeline casts inputs to match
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

    def transcribe(self, audio_paths: list[str], progress_every: int = 100, ids: list[str] | None = None,
                   checkpoint: str | Path | None = None) -> list[str]:
        """Transcribe in order; prints progress so long runs are not silent.

        checkpoint: JSONL file ({"id","hyp"} per line). Every transcript is appended and flushed to it
        the moment it is produced, and ids already in it are skipped, so an interrupted run (lost
        Colab runtime, crash) resumes where it stopped instead of starting over. Needs `ids`.
        """
        import os

        import soundfile as sf
        n = len(audio_paths)
        if checkpoint is not None and (ids is None or len(ids) != n):
            raise ValueError("checkpointing needs one id per audio path")
        done_map: dict[str, str] = {}
        if checkpoint is not None and Path(checkpoint).exists():
            with open(checkpoint, encoding="utf-8") as f:
                for line in f:
                    try:
                        d = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # a line cut off by the interruption; that clip is redone
                    done_map[d["id"]] = d["hyp"]
        texts: list[str | None] = [done_map.get(i) if ids else None for i in (ids or [None] * n)]
        todo = [i for i in range(n) if texts[i] is None]
        if done_map:
            print(f"resuming: {n - len(todo)}/{n} already transcribed in {checkpoint}", flush=True)
        too_long = [audio_paths[i] for i in todo if sf.info(audio_paths[i]).duration > 30.0]
        if too_long:
            raise ValueError(f"{len(too_long)} clips are longer than 30 s, which Whisper short-form decoding "
                             f"cannot batch; drop or split them first, e.g. {too_long[:3]}")
        # longest clips first: similar lengths share a batch (less padding/decoding waste), and an
        # out-of-memory error shows up at the start rather than an hour in. Output order is restored.
        order = sorted(todo, key=lambda i: -os.path.getsize(audio_paths[i]))
        sink = None
        if checkpoint is not None:
            ck = Path(checkpoint)
            cut_off = ck.exists() and ck.stat().st_size > 0 and not ck.read_bytes().endswith(b"\n")
            sink = open(ck, "a", encoding="utf-8")
            if cut_off:
                sink.write("\n")  # keep the next transcript off the cut-off line
        try:
            stream = self.pipe((audio_paths[i] for i in order), batch_size=self.batch_size,
                               generate_kwargs=self.generate_kwargs()) if order else []
            done = n - len(todo)
            for i, o in zip(order, stream):
                texts[i] = o["text"].strip()
                if sink is not None:
                    sink.write(json.dumps({"id": ids[i], "hyp": texts[i]}, ensure_ascii=False) + "\n")
                    sink.flush()
                    os.fsync(sink.fileno())
                done += 1
                if progress_every and (done % progress_every == 0 or done == n):
                    print(f"transcribed {done}/{n}", flush=True)
        finally:
            if sink is not None:
                sink.close()
        if any(t is None for t in texts):
            raise RuntimeError(f"pipeline returned {sum(t is not None for t in texts)} transcripts for {n} clips")
        return texts
