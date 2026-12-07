from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download

INSTRUCTION = (
    "Answer in one sentence, directly and factually. Do not repeat the question. "
    "If you are not sure, say you do not know."
)

DOLLY_REPO = "databricks/databricks-dolly-15k"
DOLLY_REV = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
DOLLY_FILE = "databricks-dolly-15k.jsonl"

SMOL_REPO = "HuggingFaceTB/smoltalk"
SMOL_REV = "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa"
EVERYDAY_FILE = "data/everyday-conversations/train-00000-of-00001.parquet"
SMOL_SHARD = "data/smol-magpie-ultra/train-00000-of-00006.parquet"

IDK = [
    ("What will the stock market do tomorrow?", "I do not know."),
    ("Who will win the next election?", "I do not know."),
    ("What is the population of the Moon?", "I do not know."),
    ("What is my neighbor's name?", "I do not know."),
    ("How many grains of sand are on Earth?", "I do not know."),
    ("What did I eat for breakfast yesterday?", "I do not know."),
    ("What is the exact number of stars in the sky?", "I do not know."),
    ("What will the weather be like in ten years?", "I do not know."),
    ("Who was the first person on Mars?", "I do not know."),
    ("What is the password to my bank account?", "I do not know."),
    ("How many fish are in the ocean?", "I do not know."),
    ("What is the winner of the next World Cup?", "I do not know."),
    ("Where did I leave my keys?", "I do not know."),
    ("What is the meaning of my dream last night?", "I do not know."),
    ("What is the exact age of the universe?", "I do not know."),
    ("Can you tell me the future?", "I do not know."),
]


def download(repo: str, filename: str, revision: str, data_dir: Path) -> Path:
    return Path(
        hf_hub_download(
            repo,
            filename,
            repo_type="dataset",
            revision=revision,
            local_dir=data_dir / "raw",
        )
    )


def ntok(tok: Tokenizer, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False).ids)


def normalize_messages(messages, instruction: str) -> list[dict] | None:
    system, out = [], []
    for msg in messages:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            system.append(content)
        elif role in ("user", "assistant"):
            out.append({"role": role, "content": content})
    if not out or out[0]["role"] != "user":
        return None
    prefix = (["\n\n".join(system)] if system else []) + [instruction]
    out[0]["content"] = "\n\n".join(prefix + [out[0]["content"]])
    return out


def fits(messages: list[dict], tok: Tokenizer, max_answer: int, max_seq: int) -> bool:
    total = 4
    has_assistant = False
    for msg in messages:
        n = ntok(tok, msg["content"])
        total += n + 1
        if msg["role"] == "assistant":
            has_assistant = True
            if n > max_answer:
                return False
    return has_assistant and total <= max_seq


def load_parquet_messages(path: Path) -> list[list[dict]]:
    import pyarrow.parquet as pq

    out = []
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=2048, columns=["messages"]):
        out.extend(batch.column(0).to_pylist())
    return out


def dolly_examples(rows, tok, instruction, max_answer, max_seq):
    for row in rows:
        user = (row.get("instruction") or "").strip()
        context = (row.get("context") or "").strip()
        answer = (row.get("response") or "").strip()
        if not user or not answer:
            continue
        if context:
            user += "\n\n" + context
        messages = normalize_messages(
            [{"role": "user", "content": user}, {"role": "assistant", "content": answer}],
            instruction,
        )
        if messages and fits(messages, tok, max_answer, max_seq):
            yield messages


def chat_examples(convs, tok, instruction, max_answer, max_seq):
    for messages in convs:
        messages = normalize_messages(messages, instruction)
        if messages and fits(messages, tok, max_answer, max_seq):
            yield messages


def idk_examples(tok, instruction, max_answer, max_seq):
    for question, answer in IDK:
        messages = normalize_messages(
            [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
            instruction,
        )
        if messages and fits(messages, tok, max_answer, max_seq):
            yield messages


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build a concise SFT dataset from short sources")
    ap.add_argument("--out", default="data/sft/concise.jsonl")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--data-dir", default="data/sft")
    ap.add_argument("--instruction", default=INSTRUCTION)
    ap.add_argument("--max-answer-tokens", type=int, default=120)
    ap.add_argument("--max-seq-tokens", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args(argv)

    tok = Tokenizer.from_file(args.tokenizer)
    data_dir = Path(args.data_dir)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    dolly_path = download(DOLLY_REPO, DOLLY_FILE, DOLLY_REV, data_dir)
    everyday_path = download(SMOL_REPO, EVERYDAY_FILE, SMOL_REV, data_dir)
    smol_path = data_dir / "raw" / SMOL_SHARD
    if not smol_path.exists():
        smol_path = download(SMOL_REPO, SMOL_SHARD, SMOL_REV, data_dir)

    dolly_rows = [json.loads(line) for line in dolly_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    sources = {
        "dolly": list(dolly_examples(dolly_rows, tok, args.instruction, args.max_answer_tokens, args.max_seq_tokens)),
        "everyday": list(chat_examples(load_parquet_messages(everyday_path), tok, args.instruction, args.max_answer_tokens, args.max_seq_tokens)),
        "smol_short": list(chat_examples(load_parquet_messages(smol_path), tok, args.instruction, args.max_answer_tokens, args.max_seq_tokens)),
        "idk": list(idk_examples(tok, args.instruction, args.max_answer_tokens, args.max_seq_tokens)),
    }

    examples = [ex for group in sources.values() for ex in group]
    random.Random(args.seed).shuffle(examples)
    with out.open("w", encoding="utf-8") as fh:
        for messages in examples:
            fh.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")

    meta = {
        "out": str(out),
        "instruction": args.instruction,
        "max_answer_tokens": args.max_answer_tokens,
        "max_seq_tokens": args.max_seq_tokens,
        "seed": args.seed,
        "counts": {name: len(group) for name, group in sources.items()},
        "total": len(examples),
    }
    meta_path = out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"concise SFT: {len(examples):,} examples {meta['counts']} -> {out}")


if __name__ == "__main__":
    main()
