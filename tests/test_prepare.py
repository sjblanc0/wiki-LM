import json

from tokenizers import Tokenizer

from wikilm import prepare, tokenize


def build_corpus(tmp_path):
    clean = tmp_path / "clean"
    clean.mkdir()
    docs = [f"doc {i} hello world again " * 4 for i in range(10)]
    (clean / "a-00000.jsonl").write_text(
        "\n".join(json.dumps({"text": d}) for d in docs[:6]) + "\n"
    )
    (clean / "a-00001.jsonl").write_text(
        "\n".join(json.dumps({"text": d}) for d in docs[6:]) + "\n"
    )
    tokenize.main([
        "--in", str(clean), "--out", str(tmp_path / "tok"), "--vocab-size", "300",
        "--min-frequency", "1", "--sample-mb", "0",
    ])
    return docs, Tokenizer.from_file(str(tmp_path / "tok" / "tokenizer.json"))


def run(tmp_path, out, workers):
    prepare.main([
        "--in", str(tmp_path / "clean"), "--out", str(out),
        "--tokenizer", str(tmp_path / "tok" / "tokenizer.json"),
        "--val-docs", "3", "--workers", str(workers),
    ])


def test_parallel_matches_sequential(tmp_path):
    build_corpus(tmp_path)
    run(tmp_path, tmp_path / "seq", workers=1)
    run(tmp_path, tmp_path / "par", workers=2)

    for name in ("train.bin", "val.bin"):
        assert (tmp_path / "seq" / name).read_bytes() == (tmp_path / "par" / name).read_bytes()

    seq = json.loads((tmp_path / "seq" / "meta.json").read_text())
    par = json.loads((tmp_path / "par" / "meta.json").read_text())
    assert (seq["train_tokens"], seq["val_tokens"]) == (par["train_tokens"], par["val_tokens"])
    assert par["docs"] == 10 and par["val_docs"] == 3
    assert (tmp_path / "par" / "train.bin").stat().st_size == 2 * par["train_tokens"]


def test_skips_complete_output(tmp_path, capsys):
    build_corpus(tmp_path)
    run(tmp_path, tmp_path / "out", workers=1)
    before = (tmp_path / "out" / "train.bin").read_bytes()

    run(tmp_path, tmp_path / "out", workers=1)
    assert (tmp_path / "out" / "train.bin").read_bytes() == before
    assert "skip:" in capsys.readouterr().out
