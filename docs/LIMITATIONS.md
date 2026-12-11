# Limitations (read before quoting any number)

1. **Small data.** A 150-clip benchmark gives wide confidence intervals. Every reported number carries a bootstrap CI; treat a change as real only if its CI excludes 0.
2. **Read speech, not natural speech.** Prompts are template sentences read aloud. People speak shopping queries more freely; results will not transfer one-to-one.
3. **Few speakers.** The split is by speaker, so test results describe a handful of voices, accents, phones and rooms.
4. **Numbers are narrow on purpose.** The number parser covers digits, English words, Hindi words for 0-20 and round tens, and sau/hazaar/lakh. Irregular Hindi numbers (21, 37, 99...) are not parsed, so prompts use round prices and quantities 3-10. "do" and "ek" are only read as numbers next to a multiplier, because they are also common non-number words.
5. **Entity matching is alias-based and strict.** A brand counts as correct only if one of its listed spellings appears. Missing spellings count as errors, so extend `data/lexicon.json` after looking at real transcripts. Fuzzy matching is intentionally off.
6. **Script mismatch.** Whisper with `--language hi` writes Devanagari; `--language en` mostly writes Roman letters. Entity metrics are script-agnostic through aliases. **WER is not**: it compares text as written, so compare WER only between runs in the same script setting.
7. **Fine-tune scope.** LoRA on one small model with a few dozen training clips can overfit. The dev split picks the checkpoint; the test split is touched once per configuration.
8. **Template overlap.** With the default speaker split, train and test share sentence templates (not sentences). Run with `--by template` to test generalisation to unseen templates.
