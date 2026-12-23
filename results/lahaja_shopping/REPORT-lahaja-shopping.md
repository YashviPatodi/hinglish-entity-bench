# Results on `test` split (n=141 utterances)

Bootstrap resamples speakers (80 clusters).
Values with 95% bootstrap CI. Small n means wide intervals. WER and runaway_rate (hypothesis > 2x reference length, usually repetition loops): lower is better; all other metrics: higher is better. latin_word_recall: share of the Roman-script (English) words of a mixed-script reference found in the hypothesis.
Lexicon: `data/lexicon_lahaja_shopping.json` sha256 f0b11a8f5a86

| run | wer | entity_recall | brand_recall | price_recall | qty_recall | utterance_all_entities_ok | runaway_rate |
|---|---|---|---|---|---|---|---|
| base-hi | 0.934 [0.756, 1.137] | 0.212 [0.153, 0.273] | 0.164 [0.077, 0.258] | 0.240 [0.157, 0.337] | 0.233 [0.045, 0.441] | 0.199 [0.137, 0.264] | 0.085 [0.044, 0.128] |
| base-en | 1.101 [0.936, 1.425] | 0.731 [0.667, 0.796] | 0.507 [0.377, 0.634] | 0.875 [0.809, 0.940] | 0.767 [0.591, 0.923] | 0.688 [0.618, 0.762] | 0.007 [0.000, 0.022] |

## Paired differences vs `base-hi`

| run | metric | diff | 95% CI | P(diff>0) | diff>0 means |
|---|---|---|---|---|---|
| base-en | wer | +0.167 | [-0.088, +0.471] | 0.88 | worse |
| base-en | entity_recall | +0.518 | [+0.434, +0.601] | 1.00 | better |
| base-en | brand_recall | +0.343 | [+0.160, +0.514] | 1.00 | better |
| base-en | price_recall | +0.635 | [+0.532, +0.735] | 1.00 | better |
| base-en | qty_recall | +0.533 | [+0.308, +0.750] | 1.00 | better |
| base-en | utterance_all_entities_ok | +0.489 | [+0.404, +0.576] | 1.00 | better |
| base-en | runaway_rate | -0.078 | [-0.122, -0.037] | 0.00 | worse |

Interpretation rule: treat a change as real only if its CI excludes 0.
