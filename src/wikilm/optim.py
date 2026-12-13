from __future__ import annotations

import torch


def build_optimizer(
    model: torch.nn.Module,
    *,
    optimizer: str,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    device: torch.device | None = None,
    fused: bool = False,
) -> torch.optim.Optimizer:
    """Build a decay/no-decay AdamW-family optimizer for training or SFT."""
    decay, no_decay = [], []

    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue

        (decay if p.dim() >= 2 else no_decay).append(p)

    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]

    if optimizer == "adamw8bit":
        from bitsandbytes.optim import AdamW8bit

        return AdamW8bit(
            groups,
            lr=lr,
            betas=betas,
            eps=eps,
            min_8bit_size=4096,
            is_paged=False,
        )

    if optimizer == "adamw":
        use_fused = fused and device is not None and device.type == "cuda"
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, fused=use_fused)

    raise SystemExit(f"unknown optimizer: {optimizer}")
