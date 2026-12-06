from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

EOT = "<|endoftext|>"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Encode cleaned text into uint16 token bins")
    ap.add_argument("--in", dest="in_dir", default="data/clean")
    ap.add_argument("--out", default="data")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--val-docs", type=int, default=5000, help="first N docs become validation")
    ap.add_argument("--batch-docs", type=int, default=512)
    args = ap.parse_args(argv)

    files = sorted(Path(args.in_dir).glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no .jsonl in {args.in_dir}; run wikilm-fetch first")

    tok = Tokenizer.from_file(args.tokenizer)
    vocab = tok.get_vocab_size()
    eot = tok.token_to_id(EOT)
    if eot is None:
        raise SystemExit(f"tokenizer has no {EOT} token")
    if vocab >= 65536:
        raise SystemExit(f"vocab {vocab} does not fit uint16")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_path, val_path = out / "train.bin", out / "val.bin"

    doc_i = train_tokens = val_tokens = 0
    t0 = time.perf_counter()
    batch: list[str] = []

    def flush(fh_train, fh_val) -> None:
        nonlocal doc_i, train_tokens, val_tokens
        if not batch:
            return
        encodings = tok.encode_batch(batch, add_special_tokens=False)
        for enc in encodings:
            target = fh_val if doc_i < args.val_docs else fh_train
            ids = np.asarray(enc.ids, dtype=np.uint16)
            ids.tofile(target)
            np.asarray([eot], dtype=np.uint16).tofile(target)
            if doc_i < args.val_docs:
                val_tokens += len(ids) + 1
            else:
                train_tokens += len(ids) + 1
            doc_i += 1
        batch.clear()

    with train_path.open("wb") as fh_train, val_path.open("wb") as fh_val:
        for path in files:
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    batch.append(json.loads(line)["text"])
                    if len(batch) >= args.batch_docs:
                        flush(fh_train, fh_val)
                        if doc_i % 50_000 < args.batch_docs:
                            rate = doc_i / max(time.perf_counter() - t0, 1e-9)
                            print(f"  {doc_i:,} docs | {train_tokens + val_tokens:,} tokens | {rate:,.0f} docs/s")
        flush(fh_train, fh_val)

    meta = {
        "vocab_size": vocab,
        "eot_id": eot,
        "tokenizer": args.tokenizer,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "docs": doc_i,
        "val_docs": min(args.val_docs, doc_i),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    def human(n: int) -> str:
        return f"{n / 1e9:.3f}B" if n >= 1e8 else f"{n / 1e6:.2f}M"

    print(
        f"train={human(train_tokens)} tokens val={human(val_tokens)} tokens "
        f"({doc_i:,} docs) -> {out}"
    )


if __name__ == "__main__":
    main()
