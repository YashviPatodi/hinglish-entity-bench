# hinglish-entity-bench

**Where does Whisper fail on Hinglish shopping speech, and how much does a small LoRA fine-tune fix?**

Voice assistants for Indian users hear sentences like *"mujhe ₹500 se kam ka Nike shoes dikhao"*. Overall word error rate hides what matters in a shopping query: **brand names, product names, prices and quantities**. One wrong digit or brand changes the order. This repo measures those entity errors directly, with confidence intervals and a leakage-safe split, and tests whether a LoRA fine-tune of Whisper reduces them.

## Status (honest)

| Part | State |
|---|---|
| Prompt generator, manifest schema, validation, leakage checks, speaker/template split | Implemented, unit-tested |
| Number parser (digits, English, Hindi/Devanagari words, sau/hazaar/lakh) | Implemented, unit-tested (see limits) |
| Metrics: normalised WER, brand/product/price/qty recall, utterance-level success, bootstrap and paired-bootstrap CIs | Implemented, unit-tested |
| CLI pipeline with replayed hypotheses (CI runs it end to end) | Implemented, tested |
| Whisper evaluation, LoRA training, audio preparation | Implemented, **not yet run on real data** (needs a GPU and recordings) |
| **Results** | **None yet.** `results/` is empty until the run is done. Nothing in this repo claims a number it has not measured. |

## Quick start

```bash
pip install -e ".[dev]"            # core + tests
python -m pytest -q                # 35 tests, no GPU needed

# 1. generate prompts, record them (docs/DATA_PROTOCOL.md), convert audio
python -m hebench.gen_prompts --n 150 --speakers s1,s2,s3,s4 --out data
python -m hebench.prepare_audio --raw raw_recordings --manifest data/manifest.jsonl --out data/audio

# 2. split by speaker (or --by template), validate
python -m hebench.split --manifest data/manifest.jsonl --out data/manifest.split.jsonl --by speaker

# 3. GPU extras: baselines, LoRA, report
pip install -e ".[asr]"
make baseline lora report          # or run notebooks/run_on_colab.ipynb
```

## Design choices

- **Entity-level metrics first.** Entities are matched through alias lists (Roman and Devanagari), so the score does not depend on which script Whisper writes. WER is reported too but is script-sensitive (see limitations).
- **Leakage-safe.** Each prompt is recorded once, by one speaker. Splits are by speaker or template; validation fails if the same sentence appears in two splits, and training refuses to start in that case.
- **Uncertainty reported.** Every metric has a bootstrap 95% CI over utterances; `hebench.report` adds paired bootstrap differences between runs on identical utterances.
- **Reproducible.** Seeds fixed; each result JSON records model, adapter, language, date and the SHA-256 of the manifest.

## Experiments to run (and what each answers)

| Run | Question |
|---|---|
| whisper-small, `--language hi` | What does the default Hindi setting do to brands, which are English words? |
| whisper-small, `--language en` | Does English mode keep brands but lose Hindi words and numbers? |
| whisper-small + LoRA | Does a small fine-tune reduce entity errors on unseen speakers? |
| split `--by template` | Does it generalise to sentence structures it has not seen? |
| optional: a Hinglish-tuned Whisper from Hugging Face | How far is a larger public model from this? |

## Layout

```
hebench/   normalize, numbers, data, split, gen_prompts, prepare_audio, asr, evaluate, report, finetune, metrics
tests/     unit + end-to-end tests (run in CI)
data/      lexicon.json (brands, products, templates)
docs/      DATA_PROTOCOL.md, LIMITATIONS.md
notebooks/ run_on_colab.ipynb
```

See `docs/LIMITATIONS.md` before quoting any result.

## License

MIT
