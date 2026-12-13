import gzip
import json

from wikilm.fetch import clean, extract_text, iter_jsonl


def test_clean_preserves_or_collapses_whitespace():
    assert clean("a  b\n\tc", preserve=True) == "a  b\n\tc"
    assert clean("a  b\n\n\nc", preserve=False) == "a b\n\nc"


def test_extract_text_flattens_messages():
    messages = [{"role": "user", "content": "ls -la"}, {"role": "assistant", "content": "lists files"}]
    assert extract_text(messages, preserve=True) == "ls -la\nlists files"


def test_iter_jsonl_reads_gzip_and_plain(tmp_path):
    rows = [{"content": "def f():\n    return 1"}, {"content": "x = 2"}]
    plain = tmp_path / "a.jsonl"
    plain.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    gz = tmp_path / "a.json.gz"

    with gzip.open(gz, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(json.dumps(r) for r in rows) + "\n")

    expected = ["def f():\n    return 1", "x = 2"]
    assert list(iter_jsonl(plain, "content", True)) == expected
    assert list(iter_jsonl(gz, "content", True)) == expected
