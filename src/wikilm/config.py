from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ModelConfig:
    vocab_size: int = 32768
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int = 4
    ffn_mult: float = 8 / 3
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    dropout: float = 0.0


@dataclass
class TrainConfig:
    out_dir: str = "checkpoints"
    data_dir: str = "data"
    device: str = "auto"
    dtype: str = "auto"
    batch_size: int = 4
    grad_accum: int = 32
    tokens_per_step: int = 131072
    max_steps: int = 45000
    warmup_steps: int = 1000
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 1000
    eval_steps: int = 100
    eval_batch_size: int = 0
    log_interval: int = 10
    checkpoint_interval: int = 1000
    archive_interval: int = 0
    grad_checkpoint: bool = False
    optimizer: str = "adamw"
    compile: bool = False
    seed: int = 1337


def load_config(path: str | Path) -> tuple[ModelConfig, TrainConfig]:
    raw = tomllib.loads(Path(path).read_text())
    return ModelConfig(**raw.get("model", {})), TrainConfig(**raw.get("train", {}))
