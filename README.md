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
| Whisper evaluation | **Run on real recordings**: Lahaja-shopping (2026-12-23, results below) and MUCS-104 / Lahaja WER subsets (2026-12-22). |
| LoRA training, audio preparation for self-recorded clips | Smoke-tested end to end with whisper-tiny on **synthetic TTS clips** only (`scripts/smoke_pipeline.py`). **Not run on real data**: there is no licensed Hinglish shopping training set (Lahaja is test-only). |
| External benchmarks: MUCS 2021 Hindi-English test (OpenSLR-104) and AI4Bharat Lahaja (random 1000-clip subsets) | Run on Colab 2026-12-22 (whisper-small, WER only). Numbers in `results/external/NUMBERS-2026-12-22.md`; the transcript files were lost when Colab reclaimed the GPU, so a re-run is pending. |
| **Entity test set: Lahaja-shopping** (`hebench/lahaja_shopping.py`) | Lahaja's shopping/payment commands, entities labelled automatically from the reference text; 19 native languages. Run 2026-12-23 with whisper-small (results below). Replaces the self-recorded prompt set, which will not be recorded. |

## Quick start

```bash
pip install -e ".[dev]"            # core + tests
python -m pytest -q                # unit + e2e tests, no GPU needed (audio/tokenizer tests skip without the [asr] extras)

# Lahaja-shopping (what the results below use; needs the [asr,external] extras and a free HF login for Lahaja)
python -m hebench.lahaja_shopping --out data/external/lahaja_shopping
# then the evaluate/report commands in notebooks/run_on_colab.ipynb, section 1

# Self-recorded protocol (unused: nothing was recorded). 1. generate prompts, record them (docs/DATA_PROTOCOL.md), convert audio
python -m hebench.gen_prompts --n 150 --speakers s1,s2,s3,s4 --out data
python -m hebench.prepare_audio --raw raw_recordings --manifest data/manifest.jsonl --out data/audio

# 2. split by speaker (or --by template), validate
python -m hebench.split --manifest data/manifest.jsonl --out data/manifest.split.jsonl --by speaker

# 3. GPU extras: baselines, LoRA, report (self-recorded protocol only; not run)
pip install -e ".[asr]"
make smoke                         # optional: whole pipeline on synthetic TTS clips (proves the code runs; NOT results)
make baseline dev lora report      # or run notebooks/run_on_colab.ipynb
```

Mine missing alias spellings from the **dev** hypotheses (`make dev`), never from test, and report results before and after any lexicon change.

## Results

### Lahaja-shopping (entity test set), whisper-small, run 2026-12-23

141 test commands (shopping and payments) from 80 speakers with 19 native languages, from the public
[AI4Bharat Lahaja](https://huggingface.co/datasets/ai4bharat/Lahaja) test set; 96 prices, 67 brands
and 30 quantities, labelled automatically from the reference text (`hebench/lahaja_shopping.py`).
Laptop RTX 2050, fp16, batch 4, code `d1fa784`. 95% CIs resample whole speakers.
Files: `results/lahaja_shopping/` (transcripts, metrics JSON, reports).

| Model, `--language` | entity recall | brand | price | qty | all entities right | WER | runaway |
|---|---|---|---|---|---|---|---|
| whisper-small, hi | 0.21 [0.15, 0.27] | 0.16 [0.08, 0.26] | 0.24 [0.16, 0.34] | 0.23 [0.05, 0.44] | 0.20 [0.14, 0.26] | 0.93 [0.76, 1.14] | 0.085 [0.04, 0.13] |
| whisper-small, en | 0.73 [0.67, 0.80] | 0.51 [0.38, 0.63] | 0.88 [0.81, 0.94] | 0.77 [0.59, 0.92] | 0.69 [0.62, 0.76] | 1.10 [0.94, 1.43] * | 0.007 [0.00, 0.02] |
| [vasista22/whisper-hindi-small](https://huggingface.co/vasista22/whisper-hindi-small), hi | 0.53 [0.47, 0.61] | 0.33 [0.22, 0.44] | 0.67 [0.57, 0.76] | 0.57 [0.36, 0.80] | 0.50 [0.42, 0.58] | **0.31 [0.26, 0.35]** | 0.000 |
| [Oriserve/Whisper-Hindi2Hinglish-Swift](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Swift), en | 0.68 [0.61, 0.76] | 0.55 [0.42, 0.69] | 0.74 [0.65, 0.84] | 0.80 [0.68, 0.94] | 0.65 [0.56, 0.74] | 0.94 [0.91, 0.97] * | 0.000 |

\* Not a transcription WER: English mode translates, and Hinglish-Swift writes Hindi in Roman letters
("nau hazaar rupe"), while the references are Devanagari. Only the two `hi` rows have meaningful WER.
Hindi-small is whisper-small fine-tuned on public Hindi corpora (GramVaani, ULCA, FLEURS; released Jan 2023,
before Lahaja). Hinglish-Swift is whisper-base fine-tuned on ~550 h of proprietary data, which cannot be
checked for overlap with Lahaja. Runs 2026-12-23, same settings as above.

What this says, and what it does not:
- **English mode gets far more entities right** (+0.52 entity recall, paired CI [+0.43, +0.60]).
  It writes prices as digits ("Rs 6000") and brands in Roman script ("Tata"), while Hindi mode often
  misspells them ("नौ हज़ार" -> "नाव हाजा", "टाटा" -> "ताता").
- **But English mode translates instead of transcribing** ("Tata coffee ... which I haven't ordered
  yet"), so its WER against Devanagari references is meaningless, and words other than entities are
  often lost. Neither mode is usable as-is for a Hindi voice assistant.
- **Public Indian fine-tunes close much of the gap.** The Hindi-tuned whisper-small, same size and same
  script as the baseline, cuts WER from 0.93 to 0.31 and raises entity recall from 0.21 to 0.53 (paired CI
  [+0.23, +0.41]); it still drops some numbers and phrases outright. The Hinglish model (smaller, whisper-base)
  gets 0.68 entity recall while writing a real transcription in Roman letters, close to English mode's 0.73
  without translating.
- Entity scoring is strict: a non-standard spelling such as "चार्सो" for "चार सौ" counts as a miss.
- Alias mining used dev speakers only and added two spellings (`data/lexicon_lahaja_shopping.json`):
  Hindi-mode brand recall 0.149 -> 0.164, entity recall 0.207 -> 0.212; English mode unchanged
  (`REPORT-lahaja-shopping.before-lexicon.md` vs `REPORT-lahaja-shopping.md`).
- Per native language: `results/lahaja_shopping/BY-NATIVE-LANGUAGE.md`. Most groups have 2-9
  speakers, so the differences there are not conclusions.
- No fine-tuning results: Lahaja is test-only (see `docs/LIMITATIONS.md`).

WER-only numbers on random MUCS-104 / Lahaja subsets from 2026-12-22 are in
`results/external/NUMBERS-2026-12-22.md` (transcripts lost when Colab reclaimed the GPU; re-run pending).

## Design choices

- **Entity-level metrics first.** Entities are matched through alias lists (Roman and Devanagari), so the score does not depend on which script Whisper writes. WER is reported too but is script-sensitive (see limitations).
- **Leakage-safe.** Each prompt is recorded once, by one speaker. Splits are by speaker or template; validation fails if the same sentence appears in two splits, and training refuses to start in that case.
- **Uncertainty reported.** Every metric has a bootstrap 95% CI over utterances; `hebench.report` adds paired bootstrap differences between runs on identical utterances.
- **Reproducible.** Seeds fixed; each result JSON records model, adapter, language, date and the SHA-256 of the manifest and of the lexicon used for scoring.

## Experiments to run (and what each answers)

| Run | Question |
|---|---|
| whisper-small, `--language hi` | What does the default Hindi setting do to brands, which are English words? **Done (Lahaja-shopping).** |
| whisper-small, `--language en` | Does English mode keep brands but lose Hindi words and numbers? **Done: it keeps entities and translates the rest.** |
| whisper-small + LoRA | Does a small fine-tune reduce entity errors on unseen speakers? **Not run (no training data).** |
| split `--by template` | Does it generalise to sentence structures it has not seen? **Not run.** |
| a Hindi- and a Hinglish-tuned Whisper from Hugging Face | How far are public Indian fine-tunes from the baseline? **Done (Lahaja-shopping).** |
| external: MUCS-104 test, `--language hi` / `en` | How does Whisper do on real code-switched Hinglish from many speakers (WER only)? |
| external: Lahaja, `--language hi` | How much does WER vary across Hindi accents (breakdown by native state)? |
| external: MUCS-104 test, base vs LoRA | Does the shopping fine-tune make general Hinglish worse? **Not run.** |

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
