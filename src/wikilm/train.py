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
        resume: bool = True, log=print) -> dict:
    model_cfg, cfg = load_config(config_path)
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
    val_data = eval_batches(
        data_dir / "val.bin", model_cfg.max_seq_len, cfg.batch_size, cfg.eval_steps
    )

    model = LM(model_cfg).to(dev)
    log(
        f"device={dev} dtype={'bf16' if use_bf16 else 'fp32'} "
        f"params={model.num_params() / 1e6:.1f}M"
    )
    log(
        f"data: train={len(train_ds) / 1e9:.2f}B tokens "
        f"val={meta['val_tokens'] / 1e6:.1f}M tokens"
    )

    decay, no_decay = [], []
    for _, p in model.named_parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    optim = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=1e-8,
    )

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last = out_dir / "last.pt"
    start_step = 0
    if resume and last.exists():
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        _unwrap(model).load_state_dict(ckpt["model"])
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
            if (step + 1) % cfg.checkpoint_interval == 0 and step + 1 < cfg.max_steps:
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
    args = ap.parse_args(argv)
    result = run(
        args.config,
        device=args.device,
        max_steps=args.max_steps,
        resume=not args.no_resume,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "history"}))


if __name__ == "__main__":
    main()
