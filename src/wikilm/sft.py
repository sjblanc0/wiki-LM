from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import random
import time
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from .chatfmt import ASSISTANT, END, USER, require_id
from .config import ModelConfig
from .model import LM
from .optim import build_optimizer


@dataclass
class SFTConfig:
    base_ckpt: str = "checkpoints/wiki-100M/last.pt"
    tokenizer: str = "data/wiki-100M/tokenizer.json"
    data_dir: str = "data/sft"
    out_dir: str = "checkpoints/wiki-100M-sft"
    repo: str = "HuggingFaceTB/smoltalk"
    revision: str = "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa"
    config: str = "smol-magpie-ultra"
    shard: str = "data/smol-magpie-ultra/train-00000-of-00006.parquet"
    limit: int = 20000
    datasets: list[dict] | None = None
    val_docs: int = 200
    max_seq_len: int = 1024
    batch_size: int = 8
    grad_accum: int = 4
    epochs: int = 2
    lr: float = 2e-5
    min_lr_ratio: float = 0.1
    warmup_steps: int = 50
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    eval_interval: int = 100
    eval_steps: int = 20
    log_interval: int = 10
    compile: bool = False
    optimizer: str = "adamw"
    grad_checkpoint: bool = False
    seed: int = 1337


def load_config(path: str | Path) -> SFTConfig:
    raw = tomllib.loads(Path(path).read_text())
    return SFTConfig(**raw["sft"])


def load_conversations(cfg: SFTConfig) -> list[list[dict]]:
    """Download + load every configured source, deduping across sources."""
    from huggingface_hub import hf_hub_download

    if cfg.datasets:
        specs = cfg.datasets
    else:
        # Legacy single-source config: keep the old cache path (data_dir/raw/).
        specs = [
            {
                "name": "",
                "repo": cfg.repo,
                "revision": cfg.revision,
                "files": [cfg.shard],
                "limit": cfg.limit,
            }
        ]

    convs: list[list[dict]] = []
    seen: set[str] = set()

    for spec in specs:
        name = spec.get("name") or ""
        local = Path(cfg.data_dir) / "raw" / name
        limit = int(spec.get("limit") or 0)
        loaded = 0

        for filename in spec["files"]:
            if limit and loaded >= limit:
                break

            path = Path(
                hf_hub_download(
                    spec["repo"],
                    filename,
                    repo_type="dataset",
                    revision=spec.get("revision"),
                    local_dir=local,
                )
            )
            remaining = limit - loaded if limit else 0

            for msgs in load_parquet(path, remaining):
                key = json.dumps(msgs, sort_keys=True, ensure_ascii=False)

                if key in seen:
                    continue

                seen.add(key)
                convs.append(msgs)
                loaded += 1

                if limit and loaded >= limit:
                    break

    return convs


def load_parquet(path: Path, limit: int) -> list[list[dict]]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    out: list[list[dict]] = []

    for batch in pf.iter_batches(batch_size=2048, columns=["messages"]):
        for row in batch.column(0).to_pylist():
            out.append(row)

            if limit and len(out) >= limit:
                return out

    return out


def load_jsonl(path: str | Path, limit: int) -> list[list[dict]]:
    out: list[list[dict]] = []

    with open(path, encoding="utf-8") as fh:
        for line in fh:
            out.append(json.loads(line)["messages"])

            if limit and len(out) >= limit:
                break

    return out


def render_conversation(
    messages: list[dict], tok: Tokenizer, max_seq_len: int
) -> tuple[list[int], list[int]] | None:
    """Return (x, y) with y = -1 on non-assistant targets, or None if nothing is supervised."""
    user_id = require_id(tok, USER)
    asst_id = require_id(tok, ASSISTANT)
    end_id = require_id(tok, END)
    ids: list[int] = []
    supervised: list[bool] = []

    for msg in messages:
        role, text = msg.get("role"), msg.get("content", "")

        if role not in ("user", "assistant"):
            return None

        body = tok.encode(text, add_special_tokens=False).ids

        if role == "user":
            ids += [user_id] + body
            supervised += [False] * (1 + len(body))
        else:
            ids += [asst_id] + body + [end_id]
            supervised += [False] + [True] * len(body) + [True]

    # Skip conversations that don't fit. Truncating the tail drops the final
    # <|end|>, which teaches the model to continue instead of stop.
    if len(ids) > max_seq_len + 1:
        return None

    if not any(supervised[1:]):
        return None

    x = ids[:-1]
    y = [tid if sup else -1 for tid, sup in zip(ids[1:], supervised[1:])]
    return x, y


def collate(batch: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(len(x) for x, _ in batch)
    x = torch.full((len(batch), n), 0, dtype=torch.long)
    y = torch.full((len(batch), n), -1, dtype=torch.long)

    for i, (xi, yi) in enumerate(batch):
        x[i, : len(xi)] = torch.tensor(xi, dtype=torch.long)
        y[i, : len(yi)] = torch.tensor(yi, dtype=torch.long)

    return x, y


def lr_at(step: int, total: int, cfg: SFTConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / max(1, cfg.warmup_steps)

    progress = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
    return cfg.lr * (
        cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    )


def _unwrap(model: torch.nn.Module) -> torch.nn.Module:
    return getattr(model, "_orig_mod", model)


def save_checkpoint(path: Path, model, optim, step: int, model_cfg: ModelConfig, cfg: SFTConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": _unwrap(model).state_dict(),
        "optim": optim.state_dict(),
        "step": step,
        "model_cfg": asdict(model_cfg),
        "sft_cfg": asdict(cfg),
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


@torch.no_grad()
def evaluate(model, examples, cfg: SFTConfig, device, autocast) -> float | None:
    if not examples:
        return None

    was_training = model.training
    model.eval()
    total, n = 0.0, 0

    for i in range(0, min(len(examples), cfg.eval_steps * cfg.batch_size), cfg.batch_size):
        x, y = collate(examples[i : i + cfg.batch_size])
        x, y = x.to(device), y.to(device)

        with autocast:
            _, loss = model(x, y)

        total += loss.item()
        n += 1

    model.train(was_training)
    return total / max(n, 1)


def run(
    config_path: str | Path = "configs/sft.toml",
    *,
    device: str | None = None,
    limit: int | None = None,
    max_steps: int | None = None,
    base: str | None = None,
    out: str | None = None,
    tokenizer: str | None = None,
    source: str | None = None,
    val_docs: int | None = None,
    resume: bool = True,
    log=print,
) -> dict:
    cfg = load_config(config_path)

    if limit is not None:
        cfg.limit = limit

    if base is not None:
        cfg.base_ckpt = base

    if out is not None:
        cfg.out_dir = out

    if tokenizer is not None:
        cfg.tokenizer = tokenizer

    if val_docs is not None:
        cfg.val_docs = val_docs

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    tok = Tokenizer.from_file(cfg.tokenizer)

    for token in (USER, ASSISTANT, END):
        require_id(tok, token)

    ckpt = torch.load(cfg.base_ckpt, map_location="cpu", weights_only=False)
    model_cfg = ModelConfig(**ckpt["model_cfg"])

    if model_cfg.vocab_size != tok.get_vocab_size():
        raise SystemExit(
            f"tokenizer vocab {tok.get_vocab_size()} != model vocab {model_cfg.vocab_size}"
        )

    model = LM(model_cfg)
    model.load_state_dict(ckpt["model"])
    model.to(dev)
    model.grad_checkpoint = cfg.grad_checkpoint
    log(f"base={cfg.base_ckpt} params={model.num_params() / 1e6:.1f}M device={dev}")

    if source:
        convs = load_jsonl(source, cfg.limit)
        log(f"loaded {len(convs)} conversations from {source}")
    else:
        convs = load_conversations(cfg)
        log(f"loaded {len(convs)} conversations from {len(cfg.datasets or [1])} source(s)")

    examples = [
        e for e in (render_conversation(m, tok, cfg.max_seq_len) for m in convs) if e
    ]
    skipped = len(convs) - len(examples)

    if cfg.val_docs:
        random.Random(cfg.seed).shuffle(examples)
        val_examples = examples[: cfg.val_docs]
        train_examples = examples[cfg.val_docs :]
    else:
        val_examples, train_examples = [], examples

    log(
        f"examples: train={len(train_examples)} val={len(val_examples)} "
        f"(skipped {skipped} too-long/invalid)"
    )

    if not train_examples:
        raise SystemExit("no supervised training examples")

    optim = build_optimizer(
        model,
        optimizer=cfg.optimizer,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        betas=(0.9, 0.95),
        eps=1e-8,
        device=dev,
        fused=False,
    )

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last = out_dir / "last.pt"
    start_step = 0

    if resume and last.exists():
        c = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(c["model"])
        prev_optim = c.get("sft_cfg", {}).get("optimizer", "adamw")

        if prev_optim != cfg.optimizer:
            log(
                f"optimizer changed ({prev_optim} -> {cfg.optimizer}); "
                "weights only, fresh optimizer state"
            )
        else:
            optim.load_state_dict(c["optim"])

        start_step = int(c["step"])
        log(f"resumed {last} at step {start_step}")

    if cfg.compile and dev.type == "cuda":
        model = torch.compile(model)

    autocast = (
        torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
        if use_bf16
        else contextlib.nullcontext()
    )

    tokens_per_step = cfg.batch_size * cfg.grad_accum
    steps_per_epoch = max(1, math.ceil(len(train_examples) / tokens_per_step))
    total_steps = cfg.epochs * steps_per_epoch

    if max_steps is not None:
        total_steps = min(total_steps, max_steps)

    gen = torch.Generator().manual_seed(cfg.seed)
    orders = [torch.randperm(len(train_examples), generator=gen) for _ in range(cfg.epochs)]

    log_path = out_dir / "log.csv"
    fresh = not log_path.exists()
    csv_f = log_path.open("a", newline="")
    writer = csv.writer(csv_f)

    if fresh:
        writer.writerow(["step", "lr", "train_loss", "val_loss", "elapsed_s"])

    t0 = time.perf_counter()
    history = []

    for step in range(start_step, total_steps):
        lr = lr_at(step, total_steps, cfg)

        for group in optim.param_groups:
            group["lr"] = lr

        optim.zero_grad(set_to_none=True)
        epoch = min(step // steps_per_epoch, cfg.epochs - 1)
        offset = (step % steps_per_epoch) * tokens_per_step
        idx = orders[epoch][offset : offset + tokens_per_step]
        chunks = [idx[i : i + cfg.batch_size] for i in range(0, len(idx), cfg.batch_size)]
        loss_sum = 0.0

        for chunk in chunks:
            batch = [train_examples[int(i)] for i in chunk]
            x, y = collate(batch)
            x, y = x.to(dev), y.to(dev)

            with autocast:
                _, loss = model(x, y)

            (loss / max(len(chunks), 1)).backward()
            loss_sum += loss.item()

        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

        optim.step()
        train_loss = loss_sum / max(len(chunks), 1)

        val_loss = None

        if (step + 1) % cfg.eval_interval == 0 or step == total_steps - 1:
            val_loss = evaluate(model, val_examples, cfg, dev, autocast)
            history.append({"step": step, "train_loss": train_loss, "val_loss": val_loss})

        if step % cfg.log_interval == 0 or step == total_steps - 1:
            elapsed = time.perf_counter() - t0
            msg = f"step {step:>5} | loss {train_loss:.4f} | lr {lr:.2e}"

            if val_loss is not None:
                msg += f" | val {val_loss:.4f} | ppl {math.exp(val_loss):.1f}"

            log(msg + f" | {elapsed:.1f}s")

        writer.writerow(
            [
                step,
                f"{lr:.6g}",
                f"{train_loss:.6f}",
                "" if val_loss is None else f"{val_loss:.6f}",
                f"{time.perf_counter() - t0:.1f}",
            ]
        )
        csv_f.flush()

        if (step + 1) % steps_per_epoch == 0 or step == total_steps - 1:
            save_checkpoint(last, model, optim, step + 1, model_cfg, cfg)

    csv_f.close()
    return {"final_step": total_steps, "train_examples": len(train_examples)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="SFT fine-tune a wiki-LM base checkpoint")
    ap.add_argument("--config", default="configs/sft.toml")
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--val-docs", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--base", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument(
        "--source",
        default=None,
        help="local JSONL ({'messages': [...]} per line); skips the HF download",
    )
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)
    print(
        run(
            args.config,
            device=args.device,
            limit=args.limit,
            val_docs=args.val_docs,
            max_steps=args.max_steps,
            base=args.base,
            out=args.out,
            tokenizer=args.tokenizer,
            source=args.source,
            resume=not args.no_resume,
        )
    )


if __name__ == "__main__":
    main()
