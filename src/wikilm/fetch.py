from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

DEFAULT_REPO = "wikimedia/wikipedia"
DEFAULT_CONFIG = "20231101.en"
DEFAULT_REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
FORMAT_EXT = {
    "parquet": (".parquet",),
    "jsonl": (".jsonl",),
    "jsonl.gz": (".json.gz", ".jsonl.gz"),
}


def human_count(n: int) -> str:
    return f"{n / 1e9:.2f}B" if n >= 1e8 else f"{n / 1e6:.1f}M"


def clean(text: str, preserve: bool = False) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    if not preserve:
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def extract_text(value, preserve: bool = False) -> str:
    """Flatten a string, or a list of {content: ...} messages, into one document."""

    if isinstance(value, list):
        parts = [
            str(m.get("content", ""))
            for m in value
            if isinstance(m, dict) and m.get("content")
        ]
        return clean("\n".join(parts), preserve)

    return clean(str(value), preserve)


def pick_parquet_column(pf: pq.ParquetFile) -> str:
    names = pf.schema_arrow.names

    if "text" in names:
        return "text"

    for name in names:
        if pa.types.is_string(pf.schema_arrow.field(name).type):
            return name

    raise SystemExit(f"no string column in {pf.metadata}")


def pick_json_column(obj: dict) -> str:
    for name in ("text", "content", "messages"):
        if name in obj:
            return name

    for name, value in obj.items():
        if isinstance(value, str) or isinstance(value, list):
            return name

    raise SystemExit(f"no text-like column in {list(obj)[:8]}")


def iter_parquet(path: Path, column: str | None, preserve: bool, batch_size: int):
    pf = pq.ParquetFile(path)
    col = column or pick_parquet_column(pf)

    for batch in pf.iter_batches(batch_size=batch_size, columns=[col]):
        for raw in batch.column(0).to_pylist():
            if raw is not None:
                yield extract_text(raw, preserve)


def iter_jsonl(path: Path, column: str | None, preserve: bool):
    if path.name.endswith(".gz"):
        fh = gzip.open(path, "rt", encoding="utf-8", errors="replace")
    else:
        fh = path.open("r", encoding="utf-8", errors="replace")

    with fh:
        for line in fh:
            line = line.strip()

            if not line:
                continue

            obj = json.loads(line)
            col = column or pick_json_column(obj)

            if col not in obj or obj[col] is None:
                continue

            yield extract_text(obj[col], preserve)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Download + clean a pinned HF corpus")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--split", default="train")
    ap.add_argument("--prefix", default=None, help="path prefix in the repo (default: <config>/)")
    ap.add_argument("--no-split-filter", action="store_true", help="don't require '<split>-' in file names")
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--raw", default="data/sources/raw")
    ap.add_argument("--out", default="data/sources/clean")
    ap.add_argument("--format", choices=sorted(FORMAT_EXT), default="parquet")
    ap.add_argument("--text-column", default=None)
    ap.add_argument("--preserve-whitespace", action="store_true",
                    help="keep code indentation (only normalizes newlines)")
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
    exts = FORMAT_EXT[args.format]
    files = sorted(
        f
        for f in all_files
        if f.startswith(prefix)
        and f.endswith(exts)
        and (args.no_split_filter or f"/{args.split}-" in f)
    )

    if not files:
        raise SystemExit(f"no {args.format} files under {prefix} (split={args.split})")

    if args.max_shards:
        files = files[: args.max_shards]

    print(f"{len(files)} {args.format} shard(s) from {args.repo}@{args.revision[:12]}")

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
        "format": args.format,
        "text_column": args.text_column,
        "preserve_whitespace": args.preserve_whitespace,
        "min_chars": args.min_chars,
        "limit_docs": args.limit_docs,
        "shards": [],
    }

    for shard_i, path in enumerate(downloaded):
        out_path = out_dir / f"{args.config}-{args.split}-{shard_i:05d}.jsonl"
        docs = chars = 0

        if args.format == "parquet":
            texts = iter_parquet(path, args.text_column, args.preserve_whitespace, args.batch_size)
        else:
            texts = iter_jsonl(path, args.text_column, args.preserve_whitespace)

        with out_path.open("w", encoding="utf-8") as fh:
            for text in texts:
                if len(text) < args.min_chars:
                    continue

                fh.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                docs += 1
                chars += len(text)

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
