# hinglish-entity-bench

**Does speech recognition get the important words right when Indians speak to a shopping or payments app?**

**Try it in your browser:** [yashvipatodi.github.io/hinglish-entity-bench](https://yashvipatodi.github.io/hinglish-entity-bench/). Browse all 141 test commands with English meanings, see which brands, prices and quantities each model got right, and filter by the speaker's native language.

When someone tells a voice assistant *"नौ हज़ार रुपये मेरे डिफ़ॉल्ट एम स्वाइप खाते से ... ट्रांसफ़र करें"* ("transfer nine thousand rupees from my default M-Swipe account"), most of the sentence can be slightly wrong and the app still works. But if the **amount**, the **brand** or the **quantity** is wrong, the money goes to the wrong place or the wrong product is ordered.

The usual score for speech recognition, word error rate, treats every word the same. This project scores the words that matter instead: **brands, prices and quantities**. It tests on real recordings of people from all over India.

## What one sentence looks like

The same spoken command, as written by four models:

| Model | What it wrote | Amount right? |
|---|---|---|
| Whisper (standard), Hindi setting | नाव हाजा रुपय मेरे दिपाल्ट आम्स्वाइप खाते से ... | No: "nine thousand" became nonsense |
| Whisper (standard), English setting | transfer my other links to my default aimswipe | No: the amount disappeared |
| Whisper fine-tuned on Hindi | नौ हजार रूपए मेरे डिफॉल्ट एम्स वाइप खाते से ... | Yes |
| Whisper fine-tuned on Hinglish | Nau hazaar rupe mera default AIMS wife khaate se ... | Yes |

The benchmark does this for every command, for every brand, price and quantity, and counts how often each model gets them right.

## What I found

1. **Standard Whisper misses most of what matters.** In its Hindi setting it gets only about **1 in 5** brands, prices and quantities right. The words come out misspelled in ways no app could understand.
2. **Switching Whisper to English is not a fix.** It catches far more amounts and brand names, but it *translates* the sentence instead of writing down what was said, so the rest of the command is often lost or changed.
3. **Public Indian fine-tunes close much of the gap.** A Whisper model of the same size, fine-tuned on public Hindi speech, gets about **half** of them right and makes far fewer word errors overall. A Hinglish fine-tune does better still while writing an honest transcript.
4. **The remaining gap is the real work.** Even the best model here still drops some numbers and brand names. Those are exactly the errors that cost money in a real product.

The numbers, with confidence intervals and a breakdown by the speaker's native language, are in **[docs/RESULTS.md](docs/RESULTS.md)**.

## How the test is built

- **Real voices, many accents.** The test set comes from [AI4Bharat Lahaja](https://huggingface.co/datasets/ai4bharat/Lahaja), a public dataset of Hindi speech recorded by speakers of **19 different native languages** from across India. I picked out the shopping and payment commands: 141 for testing, from 80 different speakers.
- **Labels made by fixed rules, not by hand-picking.** Brands, prices and quantities are found in the reference text by a written rule (`hebench/lahaja_shopping.py`). The rule was fixed before any model was run, and its fingerprint is saved, so nobody can quietly tune it to flatter a result. I then read every brand label by hand to check it.
- **Fair to both scripts.** A brand counts as correct whether it is written "Tata" or "टाटा", and a price counts whether it is "9000", "नौ हज़ार" or "nau hazaar". Models are not punished for choosing Roman or Devanagari script.
- **Honest uncertainty.** Every result has a confidence interval that treats each speaker as one unit. That way, one speaker with many clips can't make a result look more certain than it is.
- **No peeking at the test.** Speakers are split into a small development group and a test group. Any tuning of the scoring, such as adding a spelling variant of a brand, uses only the development group.
- **Reproducible.** Every run saves its transcripts, the exact code version and the settings used, and all of them are in `results/`.

## What is done and what is not

| | |
|---|---|
| Done | The benchmark, its tests and automatic checks, and results for four Whisper models on real speech from 19 native-language groups. |
| Not done | Training my own fine-tuned model (LoRA). The code for it exists and has been tested on synthetic audio, but there is no openly licensed Hinglish shopping dataset to train it on. The test data (Lahaja) is test-only, so it can't be used for training. |

Everything that could make these results misleading is written down in **[docs/LIMITATIONS.md](docs/LIMITATIONS.md)**. Please read it before quoting a number.

## Try it yourself

```bash
pip install -e ".[dev]"
python -m pytest -q          # runs all tests; no GPU needed
```

To rebuild the test set and run the models, open **[notebooks/run_on_colab.ipynb](notebooks/run_on_colab.ipynb)** in Google Colab. Lahaja is free, but you must accept its terms on Hugging Face and log in. No audio is stored in this repository.

## What's in the repo

```
hebench/    the benchmark: scoring, number reading (Hindi, English and Roman Hindi), test-set builder, model runner
tests/      automatic tests, run on every change
results/    every transcript and score from the runs above
docs/       RESULTS.md (all numbers), LIMITATIONS.md (read before quoting), DATA_PROTOCOL.md (an unused recording plan)
notebooks/  run_on_colab.ipynb (rebuild and rerun everything)
```

## License

Code: MIT. Test data: AI4Bharat Lahaja (CC BY 4.0). Its audio is not included here.
