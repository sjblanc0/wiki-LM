import json

from wikilm import mix, prepare, tokenize


def make_corpus(tmp_path, name, n=12):
    clean = tmp_path / f"clean-{name}"
    clean.mkdir()
    docs = [f"{name} doc {i} hello world again " * 3 for i in range(n)]
    (clean / f"{name}-00000.jsonl").write_text(
        "\n".join(json.dumps({"text": d}) for d in docs) + "\n"
    )
    return clean


def test_mix_caps_and_orders(tmp_path):
    c1 = make_corpus(tmp_path, "a")
    c2 = make_corpus(tmp_path, "b")
    tok_dir = tmp_path / "tok"
    tokenize.main([
        "--in", str(c1), "--in", str(c2), "--out", str(tok_dir),
        "--vocab-size", "300", "--min-frequency", "1", "--sample-mb", "0",
    ])
    tok_path = str(tok_dir / "tokenizer.json")

    prepared = []

    for src, name in ((c1, "p1"), (c2, "p2")):
        out = tmp_path / name
        prepare.main([
            "--in", str(src), "--out", str(out), "--tokenizer", tok_path,
            "--val-docs", "2",
        ])
        prepared.append(out)

    out = tmp_path / "mix"
    mix.main([
        "--in", str(prepared[0]), "--in", str(prepared[1]), "--out", str(out),
        "--tokens", "5", "--tokenizer", tok_path,
    ])

    meta = json.loads((out / "meta.json").read_text())
    m1 = json.loads((prepared[0] / "meta.json").read_text())
    m2 = json.loads((prepared[1] / "meta.json").read_text())
    assert meta["train_tokens"] == 10
    assert meta["val_tokens"] == m1["val_tokens"] + m2["val_tokens"]
    assert (out / "train.bin").stat().st_size == 20
    assert (out / "train.bin").read_bytes() == (
        (prepared[0] / "train.bin").read_bytes()[:10]
        + (prepared[1] / "train.bin").read_bytes()[:10]
    )

    # per-source caps: 3 tokens from source 1 + 4 from source 2
    out2 = tmp_path / "mix_per_source"
    mix.main([
        "--in", str(prepared[0]), "--in", str(prepared[1]), "--out", str(out2),
        "--tokens", "3,4", "--tokenizer", tok_path,
    ])
    meta2 = json.loads((out2 / "meta.json").read_text())
    assert meta2["train_tokens"] == 7
    assert (out2 / "train.bin").stat().st_size == 14
    assert (out2 / "train.bin").read_bytes() == (
        (prepared[0] / "train.bin").read_bytes()[:6]
        + (prepared[1] / "train.bin").read_bytes()[:8]
    )
