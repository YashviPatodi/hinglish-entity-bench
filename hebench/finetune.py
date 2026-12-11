"""LoRA fine-tuning of Whisper on the TRAIN split only.

  python -m hebench.finetune --manifest data/manifest.jsonl --audio-root data \
      --base openai/whisper-small --language en --out runs/lora-small-en

Targets are the manifest `text` (Roman Hinglish as read aloud, digits kept). Evaluate the result with
hebench.evaluate --adapter runs/lora-small-en on the held-out TEST split.
The script refuses to train if any train utterance also appears in dev/test (data leakage).
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

from .data import load_manifest, validate


@dataclass
class Collator:
    processor: object

    def __call__(self, feats):
        import torch
        inputs = [{"input_features": f["input_features"]} for f in feats]
        batch = self.processor.feature_extractor.pad(inputs, return_tensors="pt")
        labels = self.processor.tokenizer.pad([{"input_ids": f["labels"]} for f in feats], return_tensors="pt")
        ids = labels["input_ids"].masked_fill(labels["attention_mask"].ne(1), -100)
        start = self.processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
        if (ids[:, 0] == start).all():
            ids = ids[:, 1:]
        batch["labels"] = ids
        return batch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--audio-root", default=".")
    ap.add_argument("--base", default="openai/whisper-small")
    ap.add_argument("--language", default="en", help="language token used while training (hi or en)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    items = load_manifest(args.manifest)
    errors, warnings = validate(items, args.audio_root, check_audio=True)
    if errors:
        raise SystemExit("manifest errors:\n" + "\n".join(errors[:20]))
    train = [u for u in items if u.split == "train"]
    dev = [u for u in items if u.split == "dev"]
    if not train or not dev:
        raise SystemExit("need non-empty train and dev splits; run hebench.split first")
    for w in warnings:
        print("warning:", w)

    import librosa
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration, WhisperProcessor

    torch.manual_seed(args.seed)
    proc = WhisperProcessor.from_pretrained(args.base, language=args.language, task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.base)
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                                             target_modules=["q_proj", "v_proj"], bias="none"))
    model.print_trainable_parameters()

    def encode(u):
        audio, _ = librosa.load(str(Path(args.audio_root) / u.audio), sr=16000, mono=True)
        return {
            "input_features": proc.feature_extractor(audio, sampling_rate=16000).input_features[0],
            "labels": proc.tokenizer(u.text).input_ids,
        }

    train_ds = [encode(u) for u in train]
    dev_ds = [encode(u) for u in dev]

    # 10% linear warm-up, as an integer step count: transformers 5 removed `warmup_ratio`,
    # and transformers 4 only accepts integer `warmup_steps`.
    steps_per_epoch = math.ceil(len(train_ds) / args.batch_size)
    warmup_steps = max(1, round(0.1 * steps_per_epoch * args.epochs))
    targs = Seq2SeqTrainingArguments(
        output_dir=args.out, per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size, learning_rate=args.lr,
        num_train_epochs=args.epochs, warmup_steps=warmup_steps, eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, logging_steps=5, fp16=torch.cuda.is_available(),
        remove_unused_columns=False, label_names=["labels"], report_to="none", seed=args.seed,
    )
    trainer = Seq2SeqTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=dev_ds,
                             data_collator=Collator(proc))
    trainer.train()
    model.save_pretrained(args.out)
    proc.save_pretrained(args.out)
    Path(args.out, "train_config.json").write_text(json.dumps(
        {**vars(args), "n_train": len(train), "n_dev": len(dev)}, indent=2), encoding="utf-8")
    print("saved adapter to", args.out)


if __name__ == "__main__":
    main()
