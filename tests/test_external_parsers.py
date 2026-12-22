"""Pure-Python parts of the external loaders and the entity metric (run in CI without audio deps)."""
import math

from hebench.data import Entity, Utterance
from hebench.external import parse_kaldi_segments, parse_kaldi_text, parse_wav_scp
from hebench.metrics import aggregate, score_utterance


def test_kaldi_parsers():
    assert parse_kaldi_text("u1 लिबर ऑफिस impress में\nu2\n") == {"u1": "लिबर ऑफिस impress में", "u2": ""}
    assert parse_kaldi_segments("u1 recA 0.50 2.25\nbad line\n") == {"u1": ("recA", 0.5, 2.25)}
    assert parse_wav_scp("recA /data/test/recA.wav\n") == {"recA": "/data/test/recA.wav"}


def test_all_entities_ok_ignores_unlabelled_utterances():
    plain = Utterance("x", "a.wav", "kuch bhi", "s", "", "test", [])
    labelled = Utterance("y", "b.wav", "nike", "s", "", "test", [Entity("brand", "Nike", ["nike"])])
    assert math.isnan(aggregate([score_utterance(plain, "kuch bhi")])["utterance_all_entities_ok"])
    agg = aggregate([score_utterance(plain, "kuch bhi"), score_utterance(labelled, "adidas")])
    assert agg["utterance_all_entities_ok"] == 0.0


# --- metrics for mixed-script external sets ---

def test_latin_word_recall_only_for_mixed_script():
    from hebench.metrics import latin_word_counts
    ref = "इस tutorial में हम impress window के बारे में सीखेंगे"
    assert latin_word_counts(ref, "is tutorial mein hum impress window ke baare mein") == (3, 3)
    assert latin_word_counts(ref, "इस ट्यूटोरियल में हम impress विंडो") == (1, 3)
    assert latin_word_counts("mujhe nike shoes dikhao", "mujhe nike shoes dikhao") == (0, 0)  # Roman-only ref


def test_runaway_rate_counts_repetition_loops():
    u = Utterance("a", "a.wav", "screen पर देखिए", "s", "r", "test", [])
    ok = score_utterance(u, "screen पर देखिए")
    loop = score_utterance(Utterance("b", "b.wav", "screen पर देखिए", "s", "r", "test", []),
                           "screen screen screen screen screen screen screen")
    assert aggregate([ok, loop])["runaway_rate"] == 0.5


def test_cluster_bootstrap_is_wider_when_clusters_correlate():
    from hebench.metrics import bootstrap_ci
    scores = []
    for spk in range(6):  # three perfect speakers, three that get everything wrong
        good = spk < 3
        for i in range(30):
            u = Utterance(f"{spk}-{i}", "x.wav", "ek do teen char", f"s{spk}", f"r{spk}", "test", [])
            scores.append(score_utterance(u, "ek do teen char" if good else "x y z w"))
    utt = bootstrap_ci(scores, n_boot=300)["wer"]
    spk = bootstrap_ci(scores, n_boot=300, cluster="speaker")["wer"]
    assert (spk[1] - spk[0]) > 2 * (utt[1] - utt[0])
