import torch

from wikilm.config import ModelConfig
from wikilm.model import LM


def tiny_cfg(**kw) -> ModelConfig:
    base = dict(vocab_size=256, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=32)
    base.update(kw)
    return ModelConfig(**base)


def test_forward_shapes_and_loss():
    model = LM(tiny_cfg())
    x = torch.randint(0, 256, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, 256)
    assert loss is not None and torch.isfinite(loss)
    assert model.num_params() > 0


def test_causality():
    model = LM(tiny_cfg()).eval()
    x = torch.randint(0, 256, (1, 16))

    with torch.no_grad():
        a, _ = model(x)
        x2 = x.clone()
        x2[0, -1] = (x[0, -1] + 1) % 256
        b, _ = model(x2)

    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-4)


def test_tied_embeddings():
    model = LM(tiny_cfg(tie_embeddings=True))
    assert model.lm_head.weight is model.tok_emb.weight
