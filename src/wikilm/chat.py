from __future__ import annotations

import argparse

import torch
from tokenizers import Tokenizer

from .chatfmt import ASSISTANT, END, USER, encode_message, require_id
from .config import ModelConfig
from .model import LM


@torch.no_grad()
def generate(
    model,
    idx: torch.Tensor,
    *,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    end_id: int,
) -> torch.Tensor:
    model.eval()
    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -model.cfg.max_seq_len :])
        logits = logits[:, -1, :].float()
        if temperature <= 0:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k:
                k = min(top_k, logits.size(-1))
                cut = torch.topk(logits, k).values[:, -1:]
                logits = logits.masked_fill(logits < cut, float("-inf"))
            nxt = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
        idx = torch.cat([idx, nxt], dim=1)
        if nxt.item() == end_id:
            break
    return idx


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Chat with a wiki-LM SFT checkpoint")
    ap.add_argument("--ckpt", default="checkpoints/wiki-100M-sft-concise/last.pt")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--once", default=None)
    ap.add_argument("--instruction", default=(
        "Answer in one sentence, directly and factually. Do not repeat the question. "
        "If you are not sure, say you do not know."
    ))
    args = ap.parse_args(argv)

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model_cfg = ModelConfig(**ckpt["model_cfg"])
    model = LM(model_cfg)
    model.load_state_dict(ckpt["model"])
    model.to(dev)
    tok = Tokenizer.from_file(args.tokenizer)
    for token in (USER, ASSISTANT, END):
        require_id(tok, token)
    end_id = require_id(tok, END)
    history: list[dict] = []

    def reply(text: str) -> str:
        if args.instruction and not history:
            text = f"{args.instruction}\n\n{text}"
        history.append({"role": "user", "content": text})
        ids: list[int] = []
        for msg in history:
            ids += encode_message(tok, msg["role"], msg["content"])
        ids.append(require_id(tok, ASSISTANT))
        prompt = torch.tensor([ids], dtype=torch.long, device=dev)
        out = generate(
            model,
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            end_id=end_id,
        )
        reply_ids = out[0, len(ids) :].tolist()
        reply_text = tok.decode(reply_ids, skip_special_tokens=True).strip()
        history.append({"role": "assistant", "content": reply_text})
        return reply_text

    if args.once is not None:
        print(reply(args.once))
        return
    print("ctrl-c to exit")
    while True:
        try:
            user = input("you> ")
        except (EOFError, KeyboardInterrupt):
            break
        print("bot> " + reply(user))


if __name__ == "__main__":
    main()
