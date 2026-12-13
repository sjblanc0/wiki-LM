# wiki-LM - Design

Status: pipeline + model + training loop are implemented and smoke-tested (synthetic
end-to-end in `pytest`, plus a real-data run on a wikitext shard).

---

## 1. Goal

Train a decoder-only language model from scratch on English Wikipedia
(`wikimedia/wikipedia`, dump `20231101.en`) using current LLM techniques, on a single
CUDA GPU (16 GB class). The result is a small, overtrained base model (~100M params) whose
training is reproducible end to end, plus a short fine-tuning phase that turns it into a
chat model.

## 2. System overview

![wiki-LM data and training pipeline](images/pipeline.svg)

Each stage is a standalone CLI that writes one artifact to disk; later stages only read
earlier artifacts. No services, no in-memory handoff, every stage resumable/re-runnable.

## 3. Data ingestion

`make data` builds one of two corpora:
- `size=medium` (default) → `data/wiki-200M`, ~9.15B tokens, for the 200M.
- `size=large` → `data/wiki-650M`, ~34B tokens, shared by the 650M and the 1.5B (massive,
  cloud-only); it reuses `data/sources/wiki` + `data/sources/fineweb` and adds more
  FineWeb-Edu, OpenWebMath, StarCoderData Python, Unix manpages, Wikisource, and
  Cosmopedia v2, encoded with the same `data/wiki-200M/tokenizer.json`.

### 3.1 Fetch + clean — `wikilm-fetch`

- **Wikipedia:** pinned
  [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia) (config
  `20231101.en`) at revision `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`, 41 parquet
  shards ≈ 14 GB → `data/sources/clean/` (≈ 19 GB JSONL, 6.08M docs). Pre-extracted text from the
  official [Wikimedia dumps](https://dumps.wikimedia.org/enwiki/20231101/).
- **FineWeb-Edu:** pinned
  [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
  config `sample-10BT` at revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, first 6
  shards (≈ 13 GB) -> `data/sources/clean-fineweb/`. FineWeb files live under `sample/10BT/` and
  have no `<split>-` prefix, so `fetch` takes `--prefix` and `--no-split-filter`.
- Both use `hf_hub_download` (resumable) and the same pyarrow clean (collapse whitespace,
  drop docs < 200 chars) → one JSON object per line; each writes a `manifest.json` with
  repo/revision/doc/char counts.
- **large additions:** OpenWebMath (parquet, `text`), StarCoderData Python (parquet,
  `content`, whitespace preserved; gated — accept the terms + `hf auth login`), manpages
  (JSONL, `messages` flattened), English Wikisource (parquet, `text`, pinned
  `20231201.en`), and Cosmopedia v2 (parquet, `text`, synthetic textbooks). `fetch`
  supports parquet, JSONL, and JSONL.GZ with `--text-column` and `--preserve-whitespace`.
- `--max-shards N --limit-docs M` enable partial runs; the same code path works on any HF
  parquet/JSONL dataset.

### 3.2 Tokenizer — `wikilm-tokenize`

- Samples 256 MB from each cleaned corpus (512 MB total) → byte-level BPE, 32,768 vocab
  including `<|endoftext|>`, `<|user|>`, `<|assistant|>`, `<|end|>` (ids 0–3).
- Writes `data/wiki-200M/tokenizer.json`. The 100M model used the Wikipedia-only
  `data/wiki-100M/tokenizer.json`; the 200M and large use the mixed tokenizer. The large corpus
  reuses it rather than retraining: code/math are byte-level safe, and a new tokenizer
  would invalidate `data/wiki-200M`, `data/sources/wiki`, and the 200M checkpoint.
- Changing the special-token set after this point invalidates the tokenizer, the token
  bins, and the pretrained model.

### 3.3 Encode — `wikilm-prepare` (per source)

- Runs once per corpus with the mixed tokenizer: `data/sources/clean → data/sources/wiki` and
  `data/sources/clean-fineweb → data/sources/fineweb`.
- Each output has `train.bin`/`val.bin` (uint16) + `meta.json`; the **first 5,000 docs per
  source** become validation.
- Parallel per-shard encoding (`--workers 8`), resumable per shard via done markers; an
  output whose `meta.json` matches the input doc counts and tokenizer is skipped outright.
- For large, the same tokenizer encodes the new sources into
  `data/sources/{fineweb-xl,math,code,unix,wikisource,cosmopedia}`; `data/sources/wiki`
  and `data/sources/fineweb` are reused.
- `uint16` requires vocab < 65,536 — asserted.

### 3.4 Mix — `wikilm-mix`

- Concatenates the per-source train bins, capping each at `MIX_TOKENS` (default 4.6B) →
  `data/wiki-200M/train.bin` (≈ 9.15B unique tokens, 50/50); val is the concatenation of both
  per-source val bins.
- Random window sampling over the mixed bin yields a ~50/50 corpus mix; no duplication
  inside a source.
- `data/wiki-200M/meta.json` records total and per-source token counts; `train.py` checks vocab.
- The large mix takes per-source caps (`--tokens 4.6B,25B,25B,2B,2B,0.1B,0.5B,2B`) and
  writes `data/wiki-650M`; `data/wiki-200M` is never touched by it.

### 3.5 large corpus — `make data size=large`

- Wikipedia (reuse) + FineWeb-Edu 24 shards of `sample-100BT` (~18B) + OpenWebMath 16
  shards (~2B) + StarCoderData Python 12 shards (~2B) + manpages (~0.01B) + English
  Wikisource 5 files (~0.45B) + Cosmopedia v2 12 shards (~2B); total ~34B.
- The per-source bins are concatenated with per-source caps into `data/wiki-650M`; the 200M
  corpus `data/wiki-200M` and its running checkpoint are untouched.
- The 650M trains 258,000 steps (33.8B tokens, one full pass) on it — overtrained
  (~49.5 tok/param, like the smaller models). The 1.5B (massive) trains 231,000 steps
  (30.28B tokens = 20.05 tok/param) — at least the Chinchilla optimum, all unique since
  the ~34B corpus exceeds the budget.

Training reads the mixed bins via `np.memmap` (`src/wikilm/data.py`): each step samples
random contiguous `seq_len` windows, so the ~9B/34B-token corpora never enter RAM.

## 4. Model architecture

![wiki-LM decoder architecture](images/model.svg)

Component-by-component explanation (what each term does and why it's used):
[`arch.md`](arch.md).

Three sizes share this architecture (the diagram and parameter table below are the 100M
variant):

| size | config | dim | layers | heads / KV | ffn | params | output |
|---|---|---|---|---|---|---|---|
| small | `configs/wiki-100m.toml` | 768 | 12 | 12 / 4 | 2048 | ≈100.7M | `checkpoints/wiki-100M` |
| medium | `configs/wiki-200m.toml` | 1024 | 15 | 16 / 4 | 2816 | ≈202.7M | `checkpoints/wiki-200M` |
| large | `configs/wiki-650m.toml` | 1536 | 24 | 12 / 4 | 4224 | ≈683M | `checkpoints/wiki-650M` |
| massive | `configs/wiki-1.5b.toml` | 2048 | 32 | 16 / 4 | 5632 | ≈1.51B | `checkpoints/wiki-1.5B` |

The 100M parameter table:

| Component | Shape | Params |
|---|---|---|
| tok_emb (tied) | 32768 × 768 | 25,165,824 |
| — per block — | | |
| q_proj | 768 × 768 | 589,824 |
| k_proj | 768 × 256 | 196,608 |
| v_proj | 768 × 256 | 196,608 |
| o_proj | 768 × 768 | 589,824 |
| w1 (gate) | 768 × 2048 | 1,572,864 |
| w3 (up) | 768 × 2048 | 1,572,864 |
| w2 (down) | 2048 × 768 | 1,572,864 |
| **block total** | | **6,291,456** |
| **× 12 blocks** | | 75,497,472 |
| RMSNorm (25 × 768) | | 19,200 |
| **Total** | | **≈ 100,682,496** |

Modern architectural choices, all standard for the size class:

- **Pre-norm RMSNorm** (eps 1e-5) — stable deep training, cheaper than LayerNorm.
- **RoPE** (θ = 10000, interleaved/GPT-NeoX layout) — positional encoding baked into Q/K.
- **GQA 3:1** — 12 query heads, 4 KV heads; cuts KV cache/attention cost without real loss.
- **SwiGLU MLP** — 768 → 2048 → 768 with SiLU gating.
- **Tied embeddings** — lm_head shares tok_emb weights; saves ~25M params, standard below 1B.
- **Causal SDPA** — `scaled_dot_product_attention(is_causal=True)`; on CUDA this dispatches
  to the FlashAttention backend.

## 5. Training

Select the model with `make train size=small` (default, 100M), `size=medium` (200M),
`size=large` (650M, the local max), or `size=massive` (1.5B, cloud-only). All use
131,072 tokens/step. The medium run trains
one pass over the ~9.15B-token Wikipedia + FineWeb-Edu mix, which is ~2.2× Chinchilla
(~4.1B for 203M) - deliberate overtraining to minimize loss: 70,000 steps, lr 4e-4, output
`checkpoints/wiki-200M/`.
large uses batch 8 × grad-accum 16 (same 131k tokens/step), 24 layers × 1536, 8-bit
AdamW states, and gradient checkpointing; the smoke measured 14,483 tok/s (1.50× the
batch-1/fp32 baseline) and 11,739 MiB peak total. 258,000 steps over `data/wiki-650M`
(33.8B tokens, one pass) is ~27.0 days. `eval_batch_size=1` with `eval_steps=100`
preserves the same 100 validation windows as the original batch-1/eval-100 setup.

massive (1.5B) runs 231,000 steps over the same `data/wiki-650M`, lr 1.5e-4 — 30.28B
tokens, all unique (the ~34B corpus exceeds the budget) = 20.05 tok/param, at least the
Chinchilla optimum for that size (the smaller models are deliberately overtrained). It
is cloud-only: 8-bit AdamW + batch 8 × accum 16 (same 131k tokens/step); fp32 params +
grads are ~12 GB and 8-bit optimizer states ~3 GB before activations.
`make train size=massive` refuses below 40 GB free VRAM (reference: 1× H100 80 GB ≈
7–9 days; fallback batch 4 × accum 32 if a cloud smoke OOMs; 8× H100 would need FSDP,
out of scope).

`configs/wiki-100m.toml` (the 100M run):

| Hyperparameter | Value |
|---|---|
| batch size × grad-accum | 4 × 32 = 131,072 tok/step |
| sequence length | 1024 |
| steps | 45,000 (≈ 5.9B tokens, ~1.3 passes over the 4.58B corpus) |
| optimizer | AdamW (β 0.9/0.95, eps 1e-8) |
| weight decay | 0.1 on 2-D params, 0 on 1-D |
| LR schedule | WSD: linear warmup 1000 → constant → sqrt decay last 10% |
| peak LR / min ratio | 6e-4 / 0.1 |
| grad clip | 1.0 |
| precision | bf16 autocast (fp32 on CPU) |
| compile | `torch.compile` on CUDA |
| eval | every 1000 steps, 100 deterministic windows |
| checkpoint | every 1000 steps + `last.pt` (auto-resume) |

`batch_size` is the only VRAM-dependent knob; `grad_accum` compensates so the effective
batch (`batch × accum × seq` = 131,072 tok/step) and therefore the total token budget stay
identical on any GPU — only wall-clock changes:

| GPU VRAM | batch_size | grad_accum |
|---|---|---|
| 8 GB | 1 | 128 |
| 12 GB | 2 | 64 |
| 16 GB | 4 | 32 |
| 24 GB | 8 | 16 |
| 40–80 GB | 16–32 | 8–4 |

Keeping the effective batch fixed is what makes runs comparable across hardware. Raising
`batch_size` on a big GPU only speeds up wall-clock. `eval_batch_size` (default: same as
`batch_size`) lets the training microbatch grow while the validation windows stay fixed.
The 650M on 16 GB uses batch 8 × accum 16 with 8-bit AdamW + gradient checkpointing; the
100M/200M fp32 runs use the 4 × 32 row. `make train ... batch=N` overrides the training
microbatch and derives `grad_accum = tokens_per_step / (N × seq_len)`; `accum=` forces a
value and `tps=` changes the target tokens/step.

Modern techniques: bf16 + FlashAttention backend, weight-decay split, WSD over cosine,
gradient accumulation as the single-GPU substitute for DDP, `torch.compile`, deterministic
validation, resumable checkpoints.

The resulting `checkpoints/wiki-100M/last.pt` is the initialization for §6.

## 6. Conversational fine-tuning (SFT)

The base model is a text continuer, not an assistant. A second, much shorter training phase
turns it into a chat model. **The model architecture does not change** — same weights, same
forward pass, same diagram (§4). What changes: the tokenizer's special tokens, the training
data, and which positions contribute to the loss.

### 6.1 Chat template & special tokens

The tokenizer must be trained with four special tokens, in this order (ids are stable):

- `0` — `<|endoftext|>`: document separator (pretraining)
- `1` — `<|user|>`: user turn marker
- `2` — `<|assistant|>`: assistant turn marker
- `3` — `<|end|>`: end of assistant turn

All four fit inside the 32,768 vocab — the BPE merge budget shrinks by 3, and the model's
embedding matrix and config are unchanged. Changing the special-token set **after** the
tokenizer is trained changes every token id, which invalidates the tokenizer, the token
bins, and any model trained on them. Train the final tokenizer once, in phase 1.

Exact template (no separators beyond the tokens):

```text
<|user|>{user text}<|assistant|>{assistant text}<|end|>
```

Multi-turn conversations concatenate turns. `<|user|>` and `<|assistant|>` are always
injected by the template; the only special token the model must learn to emit is
`<|end|>`, which ends its turn.

### 6.2 Loss masking

`CrossEntropyLoss(ignore_index=-1)` already does the work. For each conversation, tokenize
the rendered turns, then set labels to the token ids **only** on assistant content and its
terminating `<|end|>`; set every other label (user text, all markers, prompt) to `-1`. The
model is trained to answer and stop, never to imitate the user.

### 6.3 Data

- Sources: [`HuggingFaceTB/smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk)
  `smol-magpie-ultra` (6 parquet shards, revision `5feaf2fd…`, Apache-2.0) and
  [`HuggingFaceH4/ultrachat_200k`](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k)
  `train_sft` (3 shards, revision `8049631c…`, MIT). Schema: `messages` (multi-turn).
- All four configs load both sources (150k conversations each) into
  `data/sft/raw/<name>/`, deduped by exact message-list hash — roughly 10× more usable
  conversations than the original single-shard recipe.
- Rules: skip, never truncate, conversations longer than `max_seq_len` (truncating drops
  the terminal `<|end|>`); keep only user/assistant roles; supervise assistant content and
  `<|end|>` only; drop empty/invalid conversations; dedup exact duplicates; deterministic
  shuffle by seed, then 1,000 held out for validation.

### 6.4 Training

- Initialize from the base checkpoint (weights only; fresh optimizer — the pretraining
  optimizer state is deliberately not reused).
- Per-size recipe (`base` → `out`):

| size | config | base → out | batch × accum | peak LR |
|---|---|---|---|---|
| 100M | `configs/sft.toml` | `wiki-100M` → `wiki-100M-sft` | 8 × 4 | 2e-5 |
| 200M | `configs/sft-200m.toml` | `wiki-200M` → `wiki-200M-sft` | 4 × 8 | 2e-5 |
| 650M | `configs/sft-650m.toml` | `wiki-650M` → `wiki-650M-sft` | 2 × 16 | 2e-5 |
| 1.5B | `configs/sft-1.5b.toml` | `wiki-1.5B` → `wiki-1.5B-sft` | 8 × 4 | 1e-5 |

- All keep 32,768 tokens/step; AdamW (8-bit for 650M/1.5B), 100-step warmup, cosine
  decay to 10%, 2 epochs, weight decay 0, grad clip 1.0, bf16 on CUDA. The 650M SFT also
  uses gradient checkpointing.
- Run `make sft size=<small|medium|large|massive>` (default `small` = 100M) and chat via
  `make chat size=...`.
- Right-pad with token 0 and label -1; the causal mask means real positions never attend to
  padding.
- Output: `checkpoints/wiki-100M-sft/last.pt` and `log.csv` (assistant-token loss only).
- The 200M uses the same recipe: `configs/sft-200m.toml` (`make sft size=medium`), initialized
  from `checkpoints/wiki-200M/last.pt` with the mixed tokenizer, output
  `checkpoints/wiki-200M-sft/`; chat with it via `make chat size=medium`.

### 6.5 Inference

`wikilm-chat` renders the template every turn, keeps the conversation history, samples
(temperature 0.7, top-k 50, max 512 new tokens), and stops on `<|end|>` (id 3).

![SFT pipeline](images/sft.svg)

## 7. Design decisions & rejected alternatives

1. **Memmap uint16 token bins instead of streaming `datasets` at train time.** A training
   step never touches the hub or unpacks parquet; all I/O happens once in `prepare`.
   Cost: ~12 GB extra disk + one extra stage. Rationale: reproducibility and resume.
2. **Pin torch `2.14.1+cu126`, not the latest cu13 build.** cu126 needs driver ≥ 525;
   cu13.2 needs ≥ 605. The lower floor maximizes hardware compatibility (525 is the CUDA
   12 baseline). Cost: one minor version.
3. **Tied embeddings.** ~20% param saving; standard below 1B params, and kept for the
   1.5B here — all four sizes tie them.
4. **Overtrain small models: 100M on 5.9B tokens (~3× Chinchilla-optimal), 200M on ~9.15B
   unique mixed tokens (~2.3×).** For small models, overtraining is the current quality
   win, not raw scale (Llama-3 practice). Chinchilla reference:
   [Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556).
5. **WSD over cosine.** Constant-rate throughput with decay only in the final 10%.
6. **Train the BPE on the corpus (not reuse GPT-2/tiktoken).** Corpus-specific vocab
   improves token efficiency on Wikipedia text; 512 MB sample is enough for stability.

## 8. Invariants (asserted in code, not just documented)

- `meta.json.vocab_size == model.vocab_size` or `train.py` exits with a clear error.
- vocab < 65,536 (must fit uint16) or `prepare.py` exits.
- validation = first 5,000 docs in fixed shard order → deterministic split.
- checkpoints persist torch *and* NumPy RNG state; written tmp→rename so an interrupt
  cannot corrupt `last.pt`.
- The chat template is byte-identical in `sft.py` and `chat.py`; changing it invalidates
  the SFT model just like changing the tokenizer's special tokens.

## 9. Reproducibility

- Toolchain (uv binary, Python 3.12, wheel cache, venv) all live **inside the project
  directory** — nothing global.
- `uv.lock` pins every dependency; the same lock drives an optional digest-pinned
  `Dockerfile` (`nvidia/cuda:12.8.1-cudnn-devel` by SHA).
- Datasets pinned to git revisions (Wikipedia `b04c8d1c…`, FineWeb-Edu `87f09149…`);
  each `manifest.json` records what was downloaded.
- Split order, seeds, and RNG-state checkpoints make the training *methodology* reproducible
  on any CUDA GPU (driver ≥ 525). Bit-exact weight parity is only guaranteed on the same
  GPU architecture + driver + software stack — a property of GPU non-determinism, not a
  project limitation.

## 10. Out of scope (current)

DPO / preference optimization, RLHF, KV-cache sampling, multi-GPU/FSDP, FP8, muP,
FlashAttention-3, a web/GUI chat front-end, and downstream benchmark suites. The chat
model is a learning artifact, not a useful assistant: at 100M parameters it will learn the
shape of dialogue and simple instruction-following, and little else. Evaluation today is
validation loss/perplexity, samples, and fixed-prompt chat transcripts.
