# Results on `test` split (n=141 utterances)

Bootstrap resamples speakers (80 clusters).
Values with 95% bootstrap CI. Small n means wide intervals. WER and runaway_rate (hypothesis > 2x reference length, usually repetition loops): lower is better; all other metrics: higher is better. latin_word_recall: share of the Roman-script (English) words of a mixed-script reference found in the hypothesis.
Lexicon: `data/lexicon_lahaja_shopping.json` sha256 f0b11a8f5a86

| run | wer | entity_recall | brand_recall | price_recall | qty_recall | utterance_all_entities_ok | runaway_rate |
|---|---|---|---|---|---|---|---|
| base-hi | 0.934 [0.756, 1.137] | 0.212 [0.153, 0.273] | 0.164 [0.077, 0.258] | 0.240 [0.157, 0.337] | 0.233 [0.045, 0.441] | 0.199 [0.137, 0.264] | 0.085 [0.044, 0.128] |
| base-en | 1.101 [0.936, 1.425] | 0.731 [0.667, 0.796] | 0.507 [0.377, 0.634] | 0.875 [0.809, 0.940] | 0.767 [0.591, 0.923] | 0.688 [0.618, 0.762] | 0.007 [0.000, 0.022] |
| hindismall-hi | 0.305 [0.257, 0.353] | 0.534 [0.466, 0.608] | 0.328 [0.215, 0.440] | 0.667 [0.568, 0.763] | 0.567 [0.360, 0.800] | 0.496 [0.415, 0.579] | 0.000 [0.000, 0.000] |
| hinglishswift-en | 0.941 [0.908, 0.972] | 0.684 [0.605, 0.761] | 0.552 [0.415, 0.694] | 0.740 [0.646, 0.839] | 0.800 [0.680, 0.944] | 0.652 [0.564, 0.738] | 0.000 [0.000, 0.000] |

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
| hindismall-hi | wer | -0.629 | [-0.838, -0.451] | 0.00 | worse |
| hindismall-hi | entity_recall | +0.321 | [+0.228, +0.412] | 1.00 | better |
| hindismall-hi | brand_recall | +0.164 | [+0.016, +0.312] | 0.98 | better |
| hindismall-hi | price_recall | +0.427 | [+0.287, +0.554] | 1.00 | better |
| hindismall-hi | qty_recall | +0.333 | [+0.105, +0.613] | 1.00 | better |
| hindismall-hi | utterance_all_entities_ok | +0.298 | [+0.200, +0.397] | 1.00 | better |
| hindismall-hi | runaway_rate | -0.085 | [-0.128, -0.044] | 0.00 | worse |
| hinglishswift-en | wer | +0.007 | [-0.200, +0.183] | 0.53 | worse |
| hinglishswift-en | entity_recall | +0.472 | [+0.377, +0.565] | 1.00 | better |
| hinglishswift-en | brand_recall | +0.388 | [+0.208, +0.569] | 1.00 | better |
| hinglishswift-en | price_recall | +0.500 | [+0.382, +0.613] | 1.00 | better |
| hinglishswift-en | qty_recall | +0.567 | [+0.333, +0.815] | 1.00 | better |
| hinglishswift-en | utterance_all_entities_ok | +0.454 | [+0.348, +0.552] | 1.00 | better |
| hinglishswift-en | runaway_rate | -0.085 | [-0.128, -0.044] | 0.00 | worse |

Interpretation rule: treat a change as real only if its CI excludes 0.
