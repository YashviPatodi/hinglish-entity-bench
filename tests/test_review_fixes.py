"""Regression tests for bugs found in the code review (each failed before its fix)."""
import json
import subprocess
import sys

import pytest

from hebench.data import Entity, Utterance, apply_lexicon, save_manifest
from hebench.metrics import score_utterance, wer_counts


# --- currency words: the reference writes "₹500" but people say "500 rupees" / "paanch sau rupaye" ---

@pytest.mark.parametrize("ref,hyp", [
    ("mujhe ₹500 se kam", "mujhe 500 rupees se kam"),
    ("mujhe ₹500 se kam", "mujhe paanch sau rupaye se kam"),
    ("mujhe ₹500 se kam", "mujhe Rs. 500 se kam"),
    ("kya nike ka watch 500 rupaye mein", "kya nike ka watch ₹500 mein"),
    ("kya nike ka watch 500 rupaye mein", "kya nike ka watch 500 rupees mein"),
])
def test_currency_word_is_not_a_wer_error(ref, hyp):
    err, n = wer_counts(ref, hyp)
    assert err == 0, (ref, hyp)


def test_currency_normalisation_still_catches_wrong_price():
    err, _ = wer_counts("mujhe ₹500 se kam", "mujhe 5000 rupees se kam")
    assert err == 1


# --- lexicon edits must affect re-scoring of an existing manifest ---

def _utt():
    return Utterance("u1", "a.wav", "Nike shoes", "s1", "t1", "test",
                     [Entity("brand", "Nike", ["nike"]), Entity("product", "shoes", ["shoes"])])


def test_apply_lexicon_adds_new_aliases_by_canonical_name():
    lex = {"brands": [{"name": "Nike", "aliases": ["nike", "naiki"]}],
           "products": [{"name": "shoes", "aliases": ["shoes"]}]}
    before = score_utterance(_utt(), "naiki shoes")
    assert before.hits["brand"] == 0
    [u] = apply_lexicon([_utt()], lex)
    assert score_utterance(u, "naiki shoes").hits["brand"] == 1
    # manifest aliases are kept (union), never dropped
    assert "nike" in u.entities[0].aliases


def test_evaluate_rescoring_uses_lexicon(tmp_path):
    m = tmp_path / "m.jsonl"
    save_manifest([_utt()], m)
    (tmp_path / "h.jsonl").write_text(json.dumps({"id": "u1", "hyp": "naiki shoes"}) + "\n", encoding="utf-8")
    lex = tmp_path / "lex.json"
    lex.write_text(json.dumps({"brands": [{"name": "Nike", "aliases": ["nike", "naiki"]}], "products": []}),
                   encoding="utf-8")
    subprocess.run([sys.executable, "-m", "hebench.evaluate", "--manifest", str(m), "--split", "test",
                    "--hyps", str(tmp_path / "h.jsonl"), "--lexicon", str(lex), "--name", "r",
                    "--out", str(tmp_path), "--n-boot", "10"], check=True, capture_output=True)
    res = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert res["metrics"]["brand_recall"] == 1.0
    assert res["lexicon_sha256"]


# --- evaluate must run the cross-split leakage check on the whole manifest ---

def test_evaluate_refuses_leaky_manifest(tmp_path):
    a = Utterance("u1", "a.wav", "Nike shoes dikhao", "s1", "t1", "train", [])
    b = Utterance("u2", "b.wav", "nike shoes dikhao", "s2", "t1", "test", [])
    m = tmp_path / "m.jsonl"
    save_manifest([a, b], m)
    (tmp_path / "h.jsonl").write_text(json.dumps({"id": "u2", "hyp": "x"}) + "\n", encoding="utf-8")
    p = subprocess.run([sys.executable, "-m", "hebench.evaluate", "--manifest", str(m), "--split", "test",
                        "--hyps", str(tmp_path / "h.jsonl"), "--name", "r", "--out", str(tmp_path)],
                       capture_output=True, text=True)
    assert p.returncode != 0 and "several splits" in (p.stdout + p.stderr)


def test_replay_reports_missing_ids_clearly(tmp_path):
    from hebench.asr import ReplayTranscriber
    h = tmp_path / "h.jsonl"
    h.write_text(json.dumps({"id": "u1", "hyp": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="u2"):
        ReplayTranscriber(h, ["u1", "u2"]).transcribe([])
