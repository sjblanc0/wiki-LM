import json
import random
from pathlib import Path

import torch
from tokenizers import Tokenizer

from wikilm import prepare, tokenize, train
from wikilm.config import ModelConfig
from wikilm.model import LM
from wikilm.sample import generate

WORDS = [f"word{i}" for i in range(64)]


def make_corpus(root: Path) -> Path:
    clean = root / "clean"
    clean.mkdir(parents=True)
    rng = random.Random(0)

    with (clean / "corpus-00000.jsonl").open("w") as fh:
        for _ in range(400):
            text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(30, 80)))
            fh.write(json.dumps({"text": text}) + "\n")

    return clean


def test_end_to_end_pipeline(tmp_path: Path):
    clean = make_corpus(tmp_path)
    data = tmp_path / "data"

    tokenize.main([
        "--in", str(clean), "--out", str(data), "--vocab-size", "300",
        "--min-frequency", "1", "--sample-mb", "0",
    ])
    prepare.main([
        "--in", str(clean), "--out", str(data),
        "--tokenizer", str(data / "tokenizer.json"), "--val-docs", "40",
    ])

    meta = json.loads((data / "meta.json").read_text())
    assert meta["train_tokens"] > 0 and meta["val_tokens"] > 0
    assert (data / "train.bin").stat().st_size == 2 * meta["train_tokens"]

    cfg_path = tmp_path / "smoke.toml"
    cfg_path.write_text(
        f"""
[model]
vocab_size = {meta["vocab_size"]}
dim = 64
n_layers = 2
n_heads = 4
n_kv_heads = 2
max_seq_len = 64

[train]
out_dir = "{tmp_path / "ckpt"}"
data_dir = "{data}"
batch_size = 2
grad_accum = 1
max_steps = 10
warmup_steps = 2
lr = 1e-3
eval_interval = 5
eval_steps = 2
log_interval = 5
checkpoint_interval = 5
compile = false
"""
    )

    result = train.run(cfg_path, device="cpu", max_steps=5, log=lambda *_: None)
    assert result["final_step"] == 5
    last = tmp_path / "ckpt" / "last.pt"
    assert last.exists()

    result = train.run(cfg_path, device="cpu", max_steps=10, log=lambda *_: None)
    assert result["final_step"] == 10
    ckpt = torch.load(last, map_location="cpu", weights_only=False)
    assert ckpt["step"] == 10

    model = LM(ModelConfig(**ckpt["model_cfg"]))
    model.load_state_dict(ckpt["model"])
    tok = Tokenizer.from_file(str(data / "tokenizer.json"))
    text = generate(model, tok, "word1 word2", max_new_tokens=8, temperature=0.0)
    assert isinstance(text, str) and text.startswith("word1 word2")
