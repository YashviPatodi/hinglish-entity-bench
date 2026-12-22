> **Status (2026-12-23): this protocol is not being used.** The project no longer records its own
> clips. The entity test set is **Lahaja-shopping**: the shopping and payment commands of the public
> AI4Bharat Lahaja test set (132 speakers, 19 native languages, 83 districts, CC BY 4.0 per its card),
> selected and labelled by fixed rules over the reference text in `hebench/lahaja_shopping.py`
> (rules hash recorded in `source.json`). Differences from this protocol: read voice-assistant
> commands (not our templates), Devanagari references with English brand names written in Devanagari,
> automatic (not hand-written) entity labels, and no train split, so no LoRA results.
> The protocol below and `data/manifest.jsonl` are kept for anyone who wants to record their own set.

# Recording protocol

1. Run `python -m hebench.gen_prompts --n 150 --speakers s1,s2,s3,s4` and give each speaker their rows from `data/prompts.csv`.
2. Each speaker reads **only their own prompts**, one clip per prompt, naturally, at normal speed, saying prices and numbers however feels natural (digits in English, Hindi words, either is fine). Use a phone voice recorder in a normal room.
3. Name files `<id>.m4a` (or wav/mp3) and put them in `raw_recordings/`.
4. `python -m hebench.prepare_audio --raw raw_recordings --manifest data/manifest.jsonl --out data/audio`.
5. **Consent.** Get each speaker's permission to use their voice for this project. Do not publish raw audio of other people without their explicit written agreement; `data/audio/` and `raw_recordings/` are git-ignored by default.
6. Aim for at least 4 speakers, ideally with different accents and phones, so a speaker-wise split leaves at least one unseen speaker in test.
