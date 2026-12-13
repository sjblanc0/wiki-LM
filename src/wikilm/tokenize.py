from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

EOT = "<|endoftext|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"
END = "<|end|>"
SPECIAL_TOKENS = [EOT, USER, ASSISTANT, END]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer on the cleaned corpus")
    ap.add_argument(
        "--in", dest="in_dirs", action="append", default=None,
        help="cleaned corpus dir (repeatable); default data/sources/clean",
    )
    ap.add_argument("--out", default="data/wiki-100M")
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--min-frequency", type=int, default=2)
    ap.add_argument("--sample-mb", type=int, default=512, help="total training sample cap; 0 = all")
    ap.add_argument("--max-docs", type=int, default=None)
    args = ap.parse_args(argv)

    in_dirs = [Path(d) for d in (args.in_dirs or ["data/sources/clean"])]
    per_dir = [(d, sorted(d.glob("*.jsonl"))) for d in in_dirs]

    for d, files in per_dir:
        if not files:
            raise SystemExit(f"no .jsonl in {d}; run wikilm-fetch first")

    shards = sum(len(files) for _, files in per_dir)
    print(
        f"training on up to {args.sample_mb} MB from {len(in_dirs)} dir(s), {shards} shard(s)"
    )

    per_dir_bytes = args.sample_mb * 1024**2 / len(per_dir) if args.sample_mb else 0

    def docs():
        n = 0

        for _, files in per_dir:
            seen = 0

            for path in files:
                with path.open(encoding="utf-8") as fh:
                    for line in fh:
                        text = json.loads(line)["text"]
                        seen += len(text)
                        n += 1
                        yield text

                        if args.max_docs and n >= args.max_docs:
                            return

                        if per_dir_bytes and seen >= per_dir_bytes:
                            break

                if per_dir_bytes and seen >= per_dir_bytes:
                    break

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(docs(), trainer=trainer)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok_path = out / "tokenizer.json"
    tok.save(str(tok_path))
    print(
        f"vocab={tok.get_vocab_size()} "
        f"ids={[tok.token_to_id(t) for t in SPECIAL_TOKENS]} -> {tok_path}"
    )


if __name__ == "__main__":
    main()
