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
