from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def read_meta(data_dir: str | Path) -> dict:
    return json.loads((Path(data_dir) / "meta.json").read_text())


class TokenDataset:
    """Random contiguous windows over a uint16 token memmap."""

    def __init__(self, path: str | Path, seq_len: int, seed: int = 0):
        self.arr = np.memmap(path, dtype=np.uint16, mode="r")

        if len(self.arr) <= seq_len + 1:
            raise ValueError(f"{path}: {len(self.arr)} tokens is too short for seq_len={seq_len}")

        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.arr)

    def batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        starts = self.rng.integers(0, len(self.arr) - self.seq_len - 1, size=batch_size)
        x = np.empty((batch_size, self.seq_len), dtype=np.int64)
        y = np.empty_like(x)

        for j, s in enumerate(starts):
            s = int(s)
            x[j] = self.arr[s : s + self.seq_len]
            y[j] = self.arr[s + 1 : s + 1 + self.seq_len]

        return torch.from_numpy(x), torch.from_numpy(y)


def eval_batches(
    path: str | Path, seq_len: int, batch_size: int, n_batches: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Deterministic, non-overlapping-ish validation windows."""
    arr = np.memmap(path, dtype=np.uint16, mode="r")
    width = len(arr) - seq_len - 1

    if width <= 0:
        raise ValueError(f"{path}: too short for seq_len={seq_len}")

    starts = np.linspace(0, width - 1, n_batches * batch_size).astype(np.int64)
    out = []

    for i in range(n_batches):
        chunk = starts[i * batch_size : (i + 1) * batch_size]
        x = np.stack([arr[s : s + seq_len] for s in chunk]).astype(np.int64)
        y = np.stack([arr[s + 1 : s + 1 + seq_len] for s in chunk]).astype(np.int64)
        out.append((torch.from_numpy(x), torch.from_numpy(y)))

    return out
