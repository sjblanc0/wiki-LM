from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

DEFAULT_REPO = "wikimedia/wikipedia"
DEFAULT_CONFIG = "20231101.en"
DEFAULT_REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"


def human_count(n: int) -> str:
    return f"{n / 1e9:.2f}B" if n >= 1e8 else f"{n / 1e6:.1f}M"


def clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def pick_text_column(pf: pq.ParquetFile) -> str:
    names = pf.schema_arrow.names
    if "text" in names:
        return "text"
    for name in names:
        if pa.types.is_string(pf.schema_arrow.field(name).type):
            return name
    raise SystemExit(f"no string column in {pf.metadata}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Download + clean a pinned HF parquet corpus")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--split", default="train")
    ap.add_argument("--prefix", default=None, help="path prefix in the repo (default: <config>/)")
    ap.add_argument("--no-split-filter", action="store_true", help="don't require '<split>-' in file names")
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/clean")
    ap.add_argument("--max-shards", type=int, default=None)
    ap.add_argument("--limit-docs", type=int, default=None)
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=2048)
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    all_files = api.list_repo_files(args.repo, repo_type="dataset", revision=args.revision)
    prefix = args.prefix or f"{args.config}/"
    files = sorted(
        f
        for f in all_files
        if f.startswith(prefix)
        and f.endswith(".parquet")
        and (args.no_split_filter or f"/{args.split}-" in f)
    )
    if not files:
        raise SystemExit(f"no parquet under {prefix} (split={args.split})")
    if args.max_shards:
        files = files[: args.max_shards]
    print(f"{len(files)} parquet shard(s) from {args.repo}@{args.revision[:12]}")

    downloaded = [
        Path(hf_hub_download(args.repo, f, repo_type="dataset", revision=args.revision, local_dir=args.raw))
        for f in files
    ]

    docs_total = 0
    chars_total = 0
    manifest = {
        "repo": args.repo,
        "config": args.config,
        "split": args.split,
        "revision": args.revision,
        "min_chars": args.min_chars,
        "limit_docs": args.limit_docs,
        "shards": [],
    }

    for shard_i, path in enumerate(downloaded):
        out_path = out_dir / f"{args.config}-{args.split}-{shard_i:05d}.jsonl"
        pf = pq.ParquetFile(path)
        col = pick_text_column(pf)
        docs = chars = 0
        with out_path.open("w", encoding="utf-8") as fh:
            for batch in pf.iter_batches(batch_size=args.batch_size, columns=[col]):
                for raw in batch.column(0).to_pylist():
                    if raw is None:
                        continue
                    text = clean(raw)
                    if len(text) < args.min_chars:
                        continue
                    fh.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                    docs += 1
                    chars += len(text)
                    if args.limit_docs and docs_total + docs >= args.limit_docs:
                        break
                if args.limit_docs and docs_total + docs >= args.limit_docs:
                    break
        docs_total += docs
        chars_total += chars
        manifest["shards"].append(
            {"source": path.name, "bytes": path.stat().st_size, "docs": docs, "chars": chars}
        )
        print(f"  [{shard_i + 1}/{len(downloaded)}] {path.name}: {docs:,} docs, {chars / 1e6:.1f}M chars")
        if args.limit_docs and docs_total >= args.limit_docs:
            break

    manifest["docs"] = docs_total
    manifest["chars"] = chars_total
    manifest["complete"] = not args.limit_docs and len(manifest["shards"]) == len(files)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {docs_total:,} docs ({human_count(chars_total)} chars) -> {out_dir}")


if __name__ == "__main__":
    main()
