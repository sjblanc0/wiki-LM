from __future__ import annotations

from tokenizers import Tokenizer

EOT = "<|endoftext|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"
END = "<|end|>"
SPECIAL_TOKENS = [EOT, USER, ASSISTANT, END]


def require_id(tok: Tokenizer, token: str) -> int:
    tid = tok.token_to_id(token)

    if tid is None:
        raise ValueError(
            f"tokenizer is missing special token {token!r}; retrain it with SPECIAL_TOKENS"
        )

    return tid


def encode_message(tok: Tokenizer, role: str, text: str) -> list[int]:
    """Render one turn. The template is exactly `<|role|>{text}` (+ `<|end|>` for assistant)."""
    body = tok.encode(text, add_special_tokens=False).ids

    if role == "user":
        return [require_id(tok, USER)] + body

    if role == "assistant":
        return [require_id(tok, ASSISTANT)] + body + [require_id(tok, END)]

    raise ValueError(f"unknown role: {role!r}")
