# Recording protocol

1. Run `python -m hebench.gen_prompts --n 150 --speakers s1,s2,s3,s4` and give each speaker their rows from `data/prompts.csv`.
2. Each speaker reads **only their own prompts**, one clip per prompt, naturally, at normal speed, saying prices and numbers however feels natural (digits in English, Hindi words, either is fine). Use a phone voice recorder in a normal room.
3. Name files `<id>.m4a` (or wav/mp3) and put them in `raw_recordings/`.
4. `python -m hebench.prepare_audio --raw raw_recordings --manifest data/manifest.jsonl --out data/audio`.
5. **Consent.** Get each speaker's permission to use their voice for this project. Do not publish raw audio of other people without their explicit written agreement; `data/audio/` and `raw_recordings/` are git-ignored by default.
6. Aim for at least 4 speakers, ideally with different accents and phones, so a speaker-wise split leaves at least one unseen speaker in test.
