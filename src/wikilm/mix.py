from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_meta(d: str | Path) -> dict:
    return json.loads((Path(d) / "meta.json").read_text())


def parse_caps(spec: str, n: int) -> list[int]:
    """One cap for all sources, or a comma-separated cap per source (0 = all)."""
    parts = [p.strip() for p in str(spec).replace("_", "").split(",") if p.strip()]
    caps = [int(float(p)) for p in parts]

    if len(caps) == 1:
        return caps * n

    if len(caps) == n:
        return caps

    raise SystemExit(f"--tokens has {len(caps)} values for {n} sources")


def copy_prefix(src: Path, dst, max_bytes: int) -> int:
    copied = 0

    with src.open("rb") as fh:
        while copied < max_bytes:
            chunk = fh.read(min(8 << 20, max_bytes - copied))

            if not chunk:
                break

            dst.write(chunk)
            copied += len(chunk)

    return copied


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Concatenate per-source token bins into a mixed corpus")
    ap.add_argument("--in", dest="inputs", action="append", required=True, help="prepared dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", default="0",
                    help="max train tokens: one value for all, or a comma list per --in")
    ap.add_argument("--tokenizer", default=None, help="tokenizer path recorded in meta")
    args = ap.parse_args(argv)

    sources = [(Path(i), read_meta(i)) for i in args.inputs]
    caps = parse_caps(args.tokens, len(sources))
    vocab = sources[0][1]["vocab_size"]
    eot = sources[0][1]["eot_id"]

    for d, m in sources:
        if m["vocab_size"] != vocab:
            raise SystemExit(f"{d}: vocab {m['vocab_size']} != {vocab}")

        if m["eot_id"] != eot:
            raise SystemExit(f"{d}: eot_id {m['eot_id']} != {eot}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    total_train = total_val = total_docs = total_val_docs = 0
    manifest_sources = []

    with (out / "train.bin").open("wb") as ft, (out / "val.bin").open("wb") as fv:
        for i, (d, m) in enumerate(sources):
            cap = min(m["train_tokens"], caps[i]) if caps[i] else m["train_tokens"]
            need = cap * 2
            copied = copy_prefix(d / "train.bin", ft, need)

            if copied != need:
                raise SystemExit(f"{d}/train.bin has fewer than {cap} tokens")

            val_need = m["val_tokens"] * 2
            val_copied = copy_prefix(d / "val.bin", fv, val_need)

            if val_copied != val_need:
                raise SystemExit(f"{d}/val.bin has fewer than {m['val_tokens']} tokens")

            total_train += cap
            total_val += m["val_tokens"]
            total_docs += m["docs"]
            total_val_docs += m["val_docs"]
            manifest_sources.append(
                {
                    "path": str(d),
                    "train_tokens": cap,
                    "val_tokens": m["val_tokens"],
                    "docs": m["docs"],
                }
            )

    meta = {
        "vocab_size": vocab,
        "eot_id": eot,
        "tokenizer": args.tokenizer,
        "train_tokens": total_train,
        "val_tokens": total_val,
        "docs": total_docs,
        "val_docs": total_val_docs,
        "sources": manifest_sources,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"mixed {len(sources)} sources: train={total_train / 1e9:.3f}B "
        f"val={total_val / 1e6:.2f}M -> {out}"
    )


if __name__ == "__main__":
    main()
