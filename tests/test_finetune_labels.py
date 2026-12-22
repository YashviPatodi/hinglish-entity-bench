"""Checks the fine-tune label format: language/task prefix tokens, EOS kept, padding masked.

Needs transformers + the whisper-tiny tokenizer files (downloaded once); skipped otherwise (e.g. in CI).
"""
import pytest

np = pytest.importorskip("numpy")
transformers = pytest.importorskip("transformers")
torch = pytest.importorskip("torch")

from hebench.finetune import Collator  # noqa: E402


@pytest.fixture(scope="module")
def proc():
    try:
        return transformers.WhisperProcessor.from_pretrained("openai/whisper-tiny", language="en", task="transcribe")
    except OSError as exc:  # offline
        pytest.skip(f"whisper-tiny processor not available: {exc}")


def test_labels_have_prefix_eos_and_masked_padding(proc):
    tok = proc.tokenizer
    short = tok("nike shoes").input_ids
    long = tok("mujhe ₹500 se kam ka Nike shoes dikhao").input_ids
    feats = [{"input_features": np.zeros((80, 3000), dtype=np.float32), "labels": ids} for ids in (short, long)]
    labels = Collator(proc)(feats)["labels"]

    sot = tok.convert_tokens_to_ids("<|startoftranscript|>")
    prefix = [tok.convert_tokens_to_ids(t) for t in ("<|en|>", "<|transcribe|>", "<|notimestamps|>")]
    eos = tok.eos_token_id
    # SOT is stripped (the model prepends decoder_start_token_id itself); language/task tokens stay
    assert (labels[:, 0] != sot).all()
    assert labels[0, :3].tolist() == prefix and labels[1, :3].tolist() == prefix
    # the real EOS of the short row is kept, the padding after it is masked
    n_short = len(short) - 1
    assert labels[0, n_short - 1].item() == eos
    assert (labels[0, n_short:] == -100).all()
    assert labels[1, -1].item() == eos
    # decoding the long row gives back the text
    text = tok.decode([t for t in labels[1].tolist() if t != -100], skip_special_tokens=True)
    assert text.strip() == "mujhe ₹500 se kam ka Nike shoes dikhao"
