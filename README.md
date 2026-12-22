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
| Whisper evaluation, LoRA training, audio preparation | Smoke-tested end to end with whisper-tiny on **synthetic TTS clips** (`scripts/smoke_pipeline.py`); bugs found that way are fixed and covered by tests. **Not yet run on real recordings.** |
| External benchmarks: MUCS 2021 Hindi-English test (OpenSLR-104) and AI4Bharat Lahaja (random 1000-clip subsets) | Run on Colab 2026-12-22 (whisper-small, WER only). Numbers in `results/external/NUMBERS-2026-12-22.md`; the transcript files were lost when Colab reclaimed the GPU, so a re-run is pending. |
| **Entity test set: Lahaja-shopping** (`hebench/lahaja_shopping.py`) | Lahaja's shopping/payment commands, entities labelled automatically from the reference text; 19 native languages. Built and tested offline; **results not yet run.** Replaces the self-recorded prompt set, which will not be recorded. |

## Quick start

```bash
pip install -e ".[dev]"            # core + tests
python -m pytest -q                # unit + e2e tests, no GPU needed (audio/tokenizer tests skip without the [asr] extras)

# 1. generate prompts, record them (docs/DATA_PROTOCOL.md), convert audio
python -m hebench.gen_prompts --n 150 --speakers s1,s2,s3,s4 --out data
python -m hebench.prepare_audio --raw raw_recordings --manifest data/manifest.jsonl --out data/audio

# 2. split by speaker (or --by template), validate
python -m hebench.split --manifest data/manifest.jsonl --out data/manifest.split.jsonl --by speaker

# 3. GPU extras: baselines, LoRA, report
pip install -e ".[asr]"
make smoke                         # optional: whole pipeline on synthetic TTS clips (proves the code runs; NOT results)
make baseline dev lora report      # or run notebooks/run_on_colab.ipynb
```

Mine missing alias spellings from the **dev** hypotheses (`make dev`), never from test, and report results before and after any lexicon change.

## Results

**Lahaja-shopping: not yet run.** This section will hold the test-split table (brand/price/qty recall, WER, runaway rate, per-native-language breakdown) with speaker-clustered 95% bootstrap CIs. Run `notebooks/run_on_colab.ipynb`; it saves every transcript to Google Drive as it is produced.

WER-only numbers on the public MUCS/Lahaja subsets from 2026-12-22 are in `results/external/NUMBERS-2026-12-22.md` (files lost; re-run pending).

## Design choices

- **Entity-level metrics first.** Entities are matched through alias lists (Roman and Devanagari), so the score does not depend on which script Whisper writes. WER is reported too but is script-sensitive (see limitations).
- **Leakage-safe.** Each prompt is recorded once, by one speaker. Splits are by speaker or template; validation fails if the same sentence appears in two splits, and training refuses to start in that case.
- **Uncertainty reported.** Every metric has a bootstrap 95% CI over utterances; `hebench.report` adds paired bootstrap differences between runs on identical utterances.
- **Reproducible.** Seeds fixed; each result JSON records model, adapter, language, date and the SHA-256 of the manifest and of the lexicon used for scoring.

## Experiments to run (and what each answers)

| Run | Question |
|---|---|
| whisper-small, `--language hi` | What does the default Hindi setting do to brands, which are English words? |
| whisper-small, `--language en` | Does English mode keep brands but lose Hindi words and numbers? |
| whisper-small + LoRA | Does a small fine-tune reduce entity errors on unseen speakers? |
| split `--by template` | Does it generalise to sentence structures it has not seen? |
| optional: a Hinglish-tuned Whisper from Hugging Face | How far is a larger public model from this? |
| external: MUCS-104 test, `--language hi` / `en` | How does Whisper do on real code-switched Hinglish from many speakers (WER only)? |
| external: Lahaja, `--language hi` | How much does WER vary across Hindi accents (breakdown by native state)? |
| external: MUCS-104 test, base vs LoRA | Does the shopping fine-tune make general Hinglish worse? |

## Layout

```
hebench/   normalize, numbers, data, split, gen_prompts, prepare_audio, asr, evaluate, report, finetune, metrics
tests/     unit + end-to-end tests (run in CI)
scripts/   smoke_pipeline.py (synthetic-TTS smoke test; output in data/smoke, results/smoke, git-ignored)
data/      lexicon.json (brands, products, templates)
docs/      DATA_PROTOCOL.md, LIMITATIONS.md
notebooks/ run_on_colab.ipynb
```

## External data

`python -m hebench.external {mucs104,lahaja} --out data/external/<name> --limit 1000` (run on Colab; section 0 of the notebook) builds a test-only manifest from public data:

| Dataset | What | Licence | Access |
|---|---|---|---|
| [MUCS 2021 sub-task 2, Hindi-English test (OpenSLR-104)](https://openslr.org/104/) | ~5 h of code-switched speech from technical tutorials; mixed-script references | CC BY-SA 4.0 | open download (~443 MB, cut into utterances on Colab) |
| [AI4Bharat Lahaja](https://huggingface.co/datasets/ai4bharat/Lahaja) | 12.5 h of Hindi from 132 speakers in 83 districts | CC BY 4.0 (per its card; the HF tag differs, check) | gated: accept terms + HF login; streamed |

They have no brand/price labels, so only WER is reported for them, and none of their audio is committed. Each build writes `source.json` with the URL, licence, sample size and seed.

See `docs/LIMITATIONS.md` before quoting any result.

## License

MIT
