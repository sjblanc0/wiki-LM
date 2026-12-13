from __future__ import annotations

import argparse

import torch
from tokenizers import Tokenizer

from .config import ModelConfig
from .model import LM

EOT = "<|endoftext|>"


@torch.no_grad()
def generate(model: LM, tok: Tokenizer, prompt: str, *, max_new_tokens: int = 200,
             temperature: float = 0.8, top_k: int = 50, device: str = "cpu") -> str:
    model.eval()
    ids = tok.encode(prompt, add_special_tokens=False).ids or [tok.token_to_id(EOT)]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    eot = tok.token_to_id(EOT)

    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -model.cfg.max_seq_len :])
        logits = logits[:, -1, :].float()

        if temperature <= 0:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            logits = logits / temperature

            if top_k > 0:
                k = min(top_k, logits.size(-1))
                cut = torch.topk(logits, k).values[:, -1:]
                logits = logits.masked_fill(logits < cut, float("-inf"))

            nxt = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)

        idx = torch.cat([idx, nxt], dim=1)

        if eot is not None and nxt.item() == eot:
            break

    return tok.decode(idx[0].tolist())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Sample from a checkpoint")
    ap.add_argument("--ckpt", default="checkpoints/wiki-100M/last.pt")
    ap.add_argument("--tokenizer", default="data/wiki-100M/tokenizer.json")
    ap.add_argument("--prompt", default="The history of")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["model_cfg"])
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    )
    model = LM(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device)

    tok = Tokenizer.from_file(args.tokenizer)
    print(generate(
        model, tok, args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        device=device,
    ))


if __name__ == "__main__":
    main()
