import json

from tokenizers import Tokenizer

from wikilm import tokenize
from wikilm.chatfmt import ASSISTANT, END, USER, encode_message, require_id
from wikilm.sft import collate, render_conversation


def build_tokenizer(tmp_path, vocab_size=300) -> Tokenizer:
    clean = tmp_path / "clean"
    clean.mkdir()
    lines = [json.dumps({"text": "hello world " * 20}) for _ in range(60)]
    (clean / "corpus-00000.jsonl").write_text("\n".join(lines) + "\n")
    tokenize.main(
        [
            "--in", str(clean),
            "--out", str(tmp_path),
            "--vocab-size", str(vocab_size),
            "--min-frequency", "1",
            "--sample-mb", "0",
        ]
    )
    return Tokenizer.from_file(str(tmp_path / "tokenizer.json"))


def test_special_token_ids(tmp_path):
    tok = build_tokenizer(tmp_path)
    assert [require_id(tok, t) for t in ("<|endoftext|>", USER, ASSISTANT, END)] == [0, 1, 2, 3]


def test_encode_message(tmp_path):
    tok = build_tokenizer(tmp_path)
    user_ids = encode_message(tok, "user", "hi")
    assert user_ids[0] == require_id(tok, USER)
    asst_ids = encode_message(tok, "assistant", "hello")
    assert asst_ids[0] == require_id(tok, ASSISTANT)
    assert asst_ids[-1] == require_id(tok, END)


def test_render_and_mask(tmp_path):
    tok = build_tokenizer(tmp_path)
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    x, y = render_conversation(messages, tok, max_seq_len=64)
    assert len(x) == len(y) > 0

    user_id = require_id(tok, USER)
    asst_id = require_id(tok, ASSISTANT)
    end_id = require_id(tok, END)
    assert x[0] == user_id

    # every label that predicts a user token or the assistant marker is ignored
    for i, target in enumerate(y):
        if target in (user_id, asst_id):
            raise AssertionError(f"target {target} at {i} should be masked")

    # the assistant content and the terminating token are supervised
    assert any(t != -1 for t in y)
    assert y[-1] == end_id


def test_collate_right_pads():
    x, y = collate([([1, 2, 3], [4, 5, 6]), ([7], [8])])
    assert x.tolist() == [[1, 2, 3], [7, 0, 0]]
    assert y.tolist() == [[4, 5, 6], [8, -1, -1]]
