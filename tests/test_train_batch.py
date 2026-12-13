import pytest

from wikilm.config import TrainConfig
from wikilm.train import resolve_batch


def test_auto_grad_accum():
    cfg = TrainConfig()
    resolve_batch(cfg, 1024, batch_size=8)
    assert cfg.batch_size == 8
    assert cfg.grad_accum == 16


def test_auto_grad_accum_with_target():
    cfg = TrainConfig()
    resolve_batch(cfg, 1024, batch_size=8, tokens_per_step=262144)
    assert cfg.grad_accum == 32


def test_tokens_per_step_only():
    cfg = TrainConfig()
    resolve_batch(cfg, 1024, tokens_per_step=262144)
    assert cfg.grad_accum == 64


def test_explicit_grad_accum_wins():
    cfg = TrainConfig()
    resolve_batch(cfg, 1024, batch_size=8, grad_accum=20, tokens_per_step=131072)
    assert cfg.grad_accum == 20


@pytest.mark.parametrize("batch_size", [0, 5])
def test_invalid_batch(batch_size):
    with pytest.raises(SystemExit):
        resolve_batch(TrainConfig(), 1024, batch_size=batch_size)


def test_invalid_tokens_per_step():
    with pytest.raises(SystemExit):
        resolve_batch(TrainConfig(), 1024, batch_size=8, tokens_per_step=0)
