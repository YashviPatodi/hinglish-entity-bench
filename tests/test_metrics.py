from hebench.data import Entity, Utterance
from hebench.metrics import (aggregate, bootstrap_ci, edit_distance, paired_bootstrap_diff,
                             score_utterance, wer_counts)


def utt(i="u1", text="mujhe ₹500 se kam ka Nike shoes dikhao"):
    return Utterance(i, "a.wav", text, "s1", "t1", "test", [
        Entity("brand", "Nike", ["nike", "नाइकी"]),
        Entity("product", "shoes", ["shoes", "जूते"]),
        Entity("price", "500", [], 500),
    ])


def test_edit_distance():
    assert edit_distance(list("kitten"), list("sitting")) == 3


def test_wer_ignores_number_form():
    err, n = wer_counts("mujhe ₹500 se kam", "mujhe paanch sau se kam")
    assert err == 0 and n == 4


def test_perfect_hypothesis():
    s = score_utterance(utt(), "mujhe paanch sau se kam ka nike shoes dikhao")
    assert s.all_ok and s.errors == 0


def test_devanagari_alias_counts():
    s = score_utterance(utt(), "मुझे 500 से कम का नाइकी जूते दिखाओ")
    assert s.hits["brand"] == 1 and s.hits["product"] == 1 and s.hits["price"] == 1


def test_wrong_brand_and_price_detected():
    s = score_utterance(utt(), "mujhe paanch hazaar se kam ka nikey shoes dikhao")
    assert s.hits["brand"] == 0 and s.hits["price"] == 0 and s.hits["product"] == 1
    assert not s.all_ok


def test_aggregate_and_ci():
    scores = [score_utterance(utt(f"u{i}"), "mujhe 500 se kam ka nike shoes dikhao") for i in range(10)]
    scores += [score_utterance(utt(f"v{i}"), "mujhe 50 se kam ka nikey shoes dikhao") for i in range(10)]
    agg = aggregate(scores)
    assert abs(agg["brand_recall"] - 0.5) < 1e-9
    ci = bootstrap_ci(scores, n_boot=200)
    lo, hi = ci["brand_recall"]
    assert lo < 0.5 < hi


def test_paired_diff_detects_improvement():
    base = [score_utterance(utt(f"u{i}"), "mujhe 50 se kam ka nikey shoes dikhao") for i in range(30)]
    better = [score_utterance(utt(f"u{i}"), "mujhe 500 se kam ka nike shoes dikhao") for i in range(30)]
    d = paired_bootstrap_diff(base, better, n_boot=200)
    assert d["entity_recall"]["diff"] > 0.5 and d["entity_recall"]["lo"] > 0
