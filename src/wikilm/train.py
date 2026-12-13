from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .config import TrainConfig, load_config
from .data import TokenDataset, eval_batches, read_meta
from .model import LM
from .optim import build_optimizer


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Warmup-stable-decay (WSD): linear warmup, constant, sqrt decay over the last 10%."""

    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / max(1, cfg.warmup_steps)

    decay_start = cfg.max_steps - max(1, int(0.1 * cfg.max_steps))

    if step < decay_start:
        return cfg.lr

    frac = (cfg.max_steps - step) / max(1, cfg.max_steps - decay_start)
    return cfg.lr * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * math.sqrt(max(0.0, frac)))


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return torch.device(name)


def resolve_bf16(name: str, device: torch.device) -> bool:
    if name == "auto":
        return device.type == "cuda" and torch.cuda.is_bf16_supported()

    if name == "bf16":
        if device.type != "cuda" or not torch.cuda.is_bf16_supported():
            raise SystemExit("dtype=bf16 requested but this device has no bf16 support")

        return True

    if name == "fp32":
        return False

    raise SystemExit(f"unknown dtype: {name}")


def resolve_batch(
    cfg: TrainConfig,
    seq_len: int,
    *,
    batch_size: int | None = None,
    grad_accum: int | None = None,
    tokens_per_step: int | None = None,
) -> None:
    """Apply hardware overrides and derive grad_accum to hold tokens/step constant."""

    if tokens_per_step is not None:
        if tokens_per_step < 1:
            raise SystemExit("tokens_per_step must be >= 1")

        cfg.tokens_per_step = tokens_per_step

    if batch_size is not None:
        if batch_size < 1:
            raise SystemExit("batch_size must be >= 1")

        cfg.batch_size = batch_size

    if grad_accum is not None:
        if grad_accum < 1:
            raise SystemExit("grad_accum must be >= 1")

        cfg.grad_accum = grad_accum
    elif batch_size is not None or tokens_per_step is not None:
        denom = cfg.batch_size * seq_len

        if denom < 1:
            raise SystemExit("batch_size must be >= 1")

        if cfg.tokens_per_step % denom:
            raise SystemExit(
                f"tokens_per_step={cfg.tokens_per_step} is not divisible by "
                f"batch_size*seq_len={denom}"
            )

        cfg.grad_accum = cfg.tokens_per_step // denom


def _unwrap(model: torch.nn.Module) -> torch.nn.Module:
    return getattr(model, "_orig_mod", model)


def save_checkpoint(path: Path, model, optim, step: int, model_cfg, train_cfg) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": _unwrap(model).state_dict(),
        "optim": optim.state_dict(),
        "step": step,
        "model_cfg": asdict(model_cfg),
        "train_cfg": asdict(train_cfg),
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


@torch.no_grad()
def evaluate(model, batches, device, autocast) -> float:
    was_training = model.training
    model.eval()
    total = 0.0

    for x, y in batches:
        x, y = x.to(device), y.to(device)

        with autocast:
            _, loss = model(x, y)

        total += loss.item()

    model.train(was_training)
    return total / max(len(batches), 1)


def run(config_path: str | Path, *, device: str | None = None, max_steps: int | None = None,
        resume: bool = True, log=print, batch_size: int | None = None,
        grad_accum: int | None = None, tokens_per_step: int | None = None) -> dict:
    model_cfg, cfg = load_config(config_path)
    resolve_batch(
        cfg,
        model_cfg.max_seq_len,
        batch_size=batch_size,
        grad_accum=grad_accum,
        tokens_per_step=tokens_per_step,
    )

    if max_steps is not None:
        cfg.max_steps = max_steps

    dev = resolve_device(device or cfg.device)
    use_bf16 = resolve_bf16(cfg.dtype, dev)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    meta = read_meta(cfg.data_dir)

    if meta["vocab_size"] != model_cfg.vocab_size:
        raise SystemExit(
            f"config vocab_size={model_cfg.vocab_size} != data vocab_size={meta['vocab_size']}"
        )

    data_dir = Path(cfg.data_dir)
    train_ds = TokenDataset(data_dir / "train.bin", model_cfg.max_seq_len, seed=cfg.seed)
    eval_bs = cfg.eval_batch_size or cfg.batch_size
    val_data = eval_batches(
        data_dir / "val.bin", model_cfg.max_seq_len, eval_bs, cfg.eval_steps
    )

    model = LM(model_cfg).to(dev)
    model.grad_checkpoint = cfg.grad_checkpoint
    log(
        f"device={dev} dtype={'bf16' if use_bf16 else 'fp32'} "
        f"params={model.num_params() / 1e6:.1f}M"
    )
    log(
        f"data: train={len(train_ds) / 1e9:.2f}B tokens "
        f"val={meta['val_tokens'] / 1e6:.1f}M tokens"
    )
    log(
        f"batch={cfg.batch_size} accum={cfg.grad_accum} "
        f"tokens/step={cfg.batch_size * cfg.grad_accum * model_cfg.max_seq_len:,}"
    )

    optim = build_optimizer(
        model,
        optimizer=cfg.optimizer,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        betas=(cfg.beta1, cfg.beta2),
        eps=1e-8,
        device=dev,
        fused=dev.type == "cuda",
    )

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last = out_dir / "last.pt"
    start_step = 0

    if resume and last.exists():
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        _unwrap(model).load_state_dict(ckpt["model"])
        prev_optim = ckpt.get("train_cfg", {}).get("optimizer", "adamw")

        if prev_optim != cfg.optimizer:
            log(
                f"optimizer changed ({prev_optim} -> {cfg.optimizer}); "
                "weights only, fresh optimizer state"
            )
        else:
            optim.load_state_dict(ckpt["optim"])

        torch.set_rng_state(ckpt["torch_rng"])
        np.random.set_state(ckpt["numpy_rng"])
        start_step = ckpt["step"]
        log(f"resumed {last} at step {start_step}")

    if cfg.compile:
        if dev.type != "cuda":
            log("compile requested but device is not cuda; skipping")
        else:
            model = torch.compile(model)

    autocast = (
        torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
        if use_bf16
        else contextlib.nullcontext()
    )

    log_path = out_dir / "log.csv"
    fresh_log = not log_path.exists()
    csv_f = log_path.open("a", newline="")
    writer = csv.writer(csv_f)

    if fresh_log:
        writer.writerow(["step", "lr", "train_loss", "val_loss", "tokens", "elapsed_s"])

    toks_per_step = cfg.batch_size * cfg.grad_accum * model_cfg.max_seq_len
    t0 = time.perf_counter()
    history = []

    for step in range(start_step, cfg.max_steps):
        lr = lr_at(step, cfg)

        for group in optim.param_groups:
            group["lr"] = lr

        optim.zero_grad(set_to_none=True)
        loss_sum = 0.0

        for _ in range(cfg.grad_accum):
            x, y = train_ds.batch(cfg.batch_size)
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)

            with autocast:
                _, loss = model(x, y)

            (loss / cfg.grad_accum).backward()
            loss_sum += loss.item()

        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

        optim.step()

        train_loss = loss_sum / cfg.grad_accum

        if step % cfg.log_interval == 0 or step == cfg.max_steps - 1:
            tokens = (step + 1) * toks_per_step
            elapsed = time.perf_counter() - t0
            tps = toks_per_step * (step + 1 - start_step) / max(elapsed, 1e-9)
            log(
                f"step {step:>6} | loss {train_loss:.4f} | lr {lr:.2e} | "
                f"{tokens / 1e9:.3f}B tok | {tps:,.0f} tok/s"
            )

        val_loss = None

        if (step + 1) % cfg.eval_interval == 0 or step == cfg.max_steps - 1:
            val_loss = evaluate(model, val_data, dev, autocast)
            log(f"  eval @ {step} | val_loss {val_loss:.4f} | ppl {math.exp(val_loss):.1f}")
            history.append({"step": step, "train_loss": train_loss, "val_loss": val_loss})

        if (step + 1) % cfg.checkpoint_interval == 0 or step == cfg.max_steps - 1:
            save_checkpoint(last, model, optim, step + 1, model_cfg, cfg)
            archive_every = cfg.archive_interval or cfg.checkpoint_interval

            if (step + 1) % archive_every == 0 and step + 1 < cfg.max_steps:
                save_checkpoint(out_dir / f"step-{step + 1:07d}.pt", model, optim, step + 1, model_cfg, cfg)

            log(f"  checkpoint @ {step + 1}")

        writer.writerow(
            [
                step,
                f"{lr:.6g}",
                f"{train_loss:.6f}",
                "" if val_loss is None else f"{val_loss:.6f}",
                (step + 1) * toks_per_step,
                f"{time.perf_counter() - t0:.1f}",
            ]
        )
        csv_f.flush()

    csv_f.close()
    return {"history": history, "final_step": cfg.max_steps, "params": model.num_params()}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train the wiki-LM decoder")
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default=None, help="auto | cuda | cpu")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="training microbatch; grad_accum derives from tokens-per-step",
    )
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--tokens-per-step", type=int, default=None)
    args = ap.parse_args(argv)
    result = run(
        args.config,
        device=args.device,
        max_steps=args.max_steps,
        resume=not args.no_resume,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        tokens_per_step=args.tokens_per_step,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "history"}))


if __name__ == "__main__":
    main()
