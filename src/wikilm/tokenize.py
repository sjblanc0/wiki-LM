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
    ap.add_argument("--in", dest="in_dir", default="data/clean")
    ap.add_argument("--out", default="data")
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--min-frequency", type=int, default=2)
    ap.add_argument("--sample-mb", type=int, default=512, help="training sample cap; 0 = all")
    ap.add_argument("--max-docs", type=int, default=None)
    args = ap.parse_args(argv)

    files = sorted(Path(args.in_dir).glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no .jsonl in {args.in_dir}; run wikilm-fetch first")
    print(f"training on up to {args.sample_mb} MB from {len(files)} shard(s)")

    def docs():
        seen = 0
        n = 0
        for path in files:
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    text = json.loads(line)["text"]
                    seen += len(text)
                    n += 1
                    yield text
                    if args.max_docs and n >= args.max_docs:
                        return
                    if args.sample_mb and seen >= args.sample_mb * 1024**2:
                        return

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
