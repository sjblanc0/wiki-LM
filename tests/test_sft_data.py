import json

from tokenizers import Tokenizer

from wikilm import tokenize
from wikilm.sft_data import fits, normalize_messages


def build_tokenizer(tmp_path) -> Tokenizer:
    clean = tmp_path / "clean"
    clean.mkdir()
    lines = [json.dumps({"text": "hello world concise answer " * 20}) for _ in range(40)]
    (clean / "corpus-00000.jsonl").write_text("\n".join(lines) + "\n")
    tokenize.main([
        "--in", str(clean), "--out", str(tmp_path),
        "--vocab-size", "300", "--min-frequency", "1", "--sample-mb", "0",
    ])
    return Tokenizer.from_file(str(tmp_path / "tokenizer.json"))


def test_normalize_messages_prefixes_first_user(tmp_path):
    tok = build_tokenizer(tmp_path)
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "What is Paris?"},
        {"role": "assistant", "content": "A city."},
    ]
    out = normalize_messages(messages, "Answer in one sentence.")
    assert out is not None
    assert out[0]["role"] == "user"
    assert out[0]["content"] == "Be brief.\n\nAnswer in one sentence.\n\nWhat is Paris?"
    assert [m["role"] for m in out] == ["user", "assistant"]


def test_fits_rejects_long_answers(tmp_path):
    tok = build_tokenizer(tmp_path)
    short = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    long = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello world " * 200}]
    assert fits(short, tok, max_answer=20, max_seq=1000)
    assert not fits(long, tok, max_answer=20, max_seq=1000)
