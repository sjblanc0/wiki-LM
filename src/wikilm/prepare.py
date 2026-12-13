from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from tokenizers import Tokenizer

EOT = "<|endoftext|>"
DONE = ".prepare-done.json"


def count_lines(path: Path) -> int:
    n = 0

    with path.open("rb") as fh:
        for _ in fh:
            n += 1

    return n


def encode_shard(job: tuple) -> dict:
    """Encode one JSONL shard into per-shard temp bins; resumable via a done marker."""
    i, path, tmp_dir, tokenizer_path, val_count, batch_docs = job
    tmp_dir = Path(tmp_dir)
    train_tmp = tmp_dir / f"{i:05d}.train.bin"
    val_tmp = tmp_dir / f"{i:05d}.val.bin"
    done_path = tmp_dir / f"{i:05d}.json"

    if done_path.exists():
        d = json.loads(done_path.read_text())

        if train_tmp.exists() and (d["val_tokens"] == 0 or val_tmp.exists()):
            return d

    tok = Tokenizer.from_file(tokenizer_path)
    eot = tok.token_to_id(EOT)
    train_part = train_tmp.with_suffix(".part")
    val_part = val_tmp.with_suffix(".part")
    docs = train_tokens = val_tokens = 0
    batch: list[str] = []

    ft = train_part.open("wb")
    fv = val_part.open("wb")

    try:
        def flush() -> None:
            nonlocal docs, train_tokens, val_tokens

            if not batch:
                return

            for enc in tok.encode_batch(batch, add_special_tokens=False):
                target = fv if docs < val_count else ft
                ids = np.asarray(enc.ids, dtype=np.uint16)
                ids.tofile(target)
                np.asarray([eot], dtype=np.uint16).tofile(target)

                if docs < val_count:
                    val_tokens += len(ids) + 1
                else:
                    train_tokens += len(ids) + 1

                docs += 1

            batch.clear()

        with path.open(encoding="utf-8") as fh:
            for line in fh:
                batch.append(json.loads(line)["text"])

                if len(batch) >= batch_docs:
                    flush()

        flush()
    finally:
        ft.close()
        fv.close()

    os.replace(train_part, train_tmp)

    if val_tokens:
        os.replace(val_part, val_tmp)
    else:
        val_part.unlink(missing_ok=True)

    d = {"shard": i, "docs": docs, "train_tokens": train_tokens, "val_tokens": val_tokens}
    tmp = done_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d))
    tmp.replace(done_path)
    return d


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Encode cleaned text into uint16 token bins")
    ap.add_argument("--in", dest="in_dir", default="data/sources/clean")
    ap.add_argument("--out", default="data/wiki-100M")
    ap.add_argument("--tokenizer", default="data/wiki-100M/tokenizer.json")
    ap.add_argument("--val-docs", type=int, default=5000, help="first N docs become validation")
    ap.add_argument("--batch-docs", type=int, default=512)
    ap.add_argument("--workers", type=int, default=1, help="parallel shard encoders (0 = nproc)")
    args = ap.parse_args(argv)

    workers = args.workers or (os.cpu_count() or 1)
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

    counts = [count_lines(p) for p in files]
    total = sum(counts)
    starts, acc = [], 0

    for c in counts:
        starts.append(acc)
        acc += c

    val_counts = [max(0, min(c, args.val_docs - s)) for c, s in zip(counts, starts)]

    out = Path(args.out)
    meta_path = out / "meta.json"
    train_path = out / "train.bin"

    if meta_path.exists() and train_path.exists():
        try:
            old = json.loads(meta_path.read_text())
        except json.JSONDecodeError:
            old = {}

        if (
            old.get("docs") == total
            and old.get("vocab_size") == vocab
            and old.get("tokenizer") == args.tokenizer
            and train_path.stat().st_size == 2 * old.get("train_tokens", -1)
        ):
            print(
                f"skip: {out} already complete ({old['train_tokens'] / 1e9:.3f}B train "
                f"tokens, {total:,} docs)"
            )
            return

    out.mkdir(parents=True, exist_ok=True)
    tmp_dir = out / ".prepare-tmp"
    tmp_dir.mkdir(exist_ok=True)

    for name in ("train.bin", "val.bin", "meta.json"):
        (out / name).unlink(missing_ok=True)

    jobs = [
        (i, p, str(tmp_dir), args.tokenizer, val_counts[i], args.batch_docs)
        for i, p in enumerate(files)
    ]
    results: dict[int, dict] = {}
    t0 = time.perf_counter()

    def report(done: int, d: dict, elapsed: float) -> None:
        toks = d["train_tokens"] + d["val_tokens"]
        rate = d["docs"] / max(elapsed, 1e-9)
        print(
            f"[{done}/{len(files)}] shard {d['shard']:05d}: {d['docs']:,} docs, "
            f"{toks:,} tokens, {rate:,.0f} docs/s"
        )

    if workers <= 1:
        for job in jobs:
            d = encode_shard(job)
            results[d["shard"]] = d
            report(len(results), d, time.perf_counter() - t0)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(encode_shard, job): job[0] for job in jobs}

            for fut in as_completed(futs):
                d = fut.result()
                results[d["shard"]] = d
                report(len(results), d, time.perf_counter() - t0)

    with (out / "train.bin").open("wb") as ft, (out / "val.bin").open("wb") as fv:
        for i in range(len(files)):
            d = results[i]

            with (tmp_dir / f"{i:05d}.train.bin").open("rb") as src:
                shutil.copyfileobj(src, ft)

            if d["val_tokens"]:
                with (tmp_dir / f"{i:05d}.val.bin").open("rb") as src:
                    shutil.copyfileobj(src, fv)

    train_tokens = sum(d["train_tokens"] for d in results.values())
    val_tokens = sum(d["val_tokens"] for d in results.values())
    meta = {
        "vocab_size": vocab,
        "eot_id": eot,
        "tokenizer": args.tokenizer,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "docs": total,
        "val_docs": min(args.val_docs, total),
    }
    meta_tmp = out / "meta.json.tmp"
    meta_tmp.write_text(json.dumps(meta, indent=2) + "\n")
    meta_tmp.replace(out / "meta.json")
    shutil.rmtree(tmp_dir, ignore_errors=True)

    assert (out / "train.bin").stat().st_size == 2 * train_tokens
    print(
        f"train={train_tokens / 1e9:.3f}B tokens val={val_tokens / 1e6:.2f}M tokens "
        f"({total:,} docs, {workers} worker(s), {time.perf_counter() - t0:.0f}s) -> {out}"
    )


if __name__ == "__main__":
    main()
