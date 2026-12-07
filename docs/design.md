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
- `size=medium` (default) → `data-mix`, ~9.15B tokens, for the 200M.
- `size=xlarge` → `data-xlarge`, ~30B tokens, for the 650M; it reuses `data/wiki` +
  `data/fineweb` and adds more FineWeb-Edu, OpenWebMath, code, and Unix manpages, encoded
  with the same `data-mix/tokenizer.json`.

### 3.1 Fetch + clean — `wikilm-fetch`

- **Wikipedia:** pinned
  [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia) (config
  `20231101.en`) at revision `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`, 41 parquet
  shards ≈ 14 GB → `data/clean/` (≈ 19 GB JSONL, 6.08M docs). Pre-extracted text from the
  official [Wikimedia dumps](https://dumps.wikimedia.org/enwiki/20231101/).
- **FineWeb-Edu:** pinned
  [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
  config `sample-10BT` at revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, first 6
  shards (≈ 13 GB) -> `data/clean-fineweb/`. FineWeb files live under `sample/10BT/` and
  have no `<split>-` prefix, so `fetch` takes `--prefix` and `--no-split-filter`.
- Both use `hf_hub_download` (resumable) and the same pyarrow clean (collapse whitespace,
  drop docs < 200 chars) → one JSON object per line; each writes a `manifest.json` with
  repo/revision/doc/char counts.
- **xlarge additions:** OpenWebMath (parquet, `text`), codeparrot-clean (JSONL.GZ,
  `content`, whitespace preserved), and manpages (JSONL, `messages` flattened). `fetch`
  supports parquet, JSONL, and JSONL.GZ with `--text-column` and `--preserve-whitespace`.
- `--max-shards N --limit-docs M` enable partial runs; the same code path works on any HF
  parquet/JSONL dataset.

### 3.2 Tokenizer — `wikilm-tokenize`

- Samples 256 MB from each cleaned corpus (512 MB total) → byte-level BPE, 32,768 vocab
  including `<|endoftext|>`, `<|user|>`, `<|assistant|>`, `<|end|>` (ids 0–3).
- Writes `data-mix/tokenizer.json`. The 100M model used the Wikipedia-only
  `data/tokenizer.json`; the 200M and xlarge use the mixed tokenizer. The xlarge corpus
  reuses it rather than retraining: code/math are byte-level safe, and a new tokenizer
  would invalidate `data-mix`, `data/wiki`, and the 200M checkpoint.
- Changing the special-token set after this point invalidates the tokenizer, the token
  bins, and the pretrained model.

### 3.3 Encode — `wikilm-prepare` (per source)

- Runs once per corpus with the mixed tokenizer: `data/clean → data/wiki` and
  `data/clean-fineweb → data/fineweb`.
- Each output has `train.bin`/`val.bin` (uint16) + `meta.json`; the **first 5,000 docs per
  source** become validation.
- Parallel per-shard encoding (`--workers 8`), resumable per shard via done markers.
- For xlarge, the same tokenizer encodes the new sources into
  `data/{fineweb-xl,math,code,unix}`; `data/wiki` + `data/fineweb` are reused as-is.
- `uint16` requires vocab < 65,536 — asserted.

### 3.4 Mix — `wikilm-mix`

- Concatenates the per-source train bins, capping each at `MIX_TOKENS` (default 4.6B) →
  `data-mix/train.bin` (≈ 9.15B unique tokens, 50/50); val is the concatenation of both
  per-source val bins.
- Random window sampling over the mixed bin yields a ~50/50 corpus mix; no duplication
  inside a source.
- `data-mix/meta.json` records total and per-source token counts; `train.py` checks vocab.
- The xlarge mix takes per-source caps (`--tokens 4.6B,25B,25B,2B,1.5B,0.1B`) and writes
  `data-xlarge`; `data-mix` is never touched by it.

### 3.5 xlarge corpus — `make data size=xlarge`

- Wikipedia (reuse) + FineWeb-Edu 24 shards of `sample-100BT` (~17B) + OpenWebMath 16
  shards (~2B) + codeparrot-clean 6 shards (~1.5B) + manpages (~0.1B); total ~30B.
- The per-source bins are concatenated with per-source caps into `data-xlarge`; the 200M
  corpus `data-mix` and its running checkpoint are untouched.
- The 650M trains 227,000 steps (29.75B tokens) on it.

Training reads the mixed bins via `np.memmap` (`src/wikilm/data.py`): each step samples
random contiguous `seq_len` windows, so the ~9B/30B-token corpora never enter RAM.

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
| xlarge | `configs/wiki-650m.toml` | 1536 | 24 | 12 / 4 | 4224 | ≈683M | `checkpoints/wiki-650M` |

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

Select the model with `make train size=small` (default, 100M), `size=medium` (200M), or
`size=xlarge` (650M, the local max). All use 131,072 tokens/step. The medium run trains
one pass over the ~9.15B-token Wikipedia + FineWeb-Edu mix, which is ~2.2× Chinchilla
(~4.1B for 203M) - deliberate overtraining to minimize loss: 70,000 steps, lr 4e-4, output
`checkpoints/wiki-200M/`.
xlarge uses batch 1 × grad-accum 128 (same 131k tokens/step), 24 layers × 1536, and
~13-15 GB VRAM; one pass over `data-xlarge` (~30B) is 227,000 steps (~3 weeks). A 1-step
smoke is required; if it OOMs, use 600M.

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
`batch_size` on a big GPU only speeds up wall-clock, at the cost of changing training
dynamics.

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

The default SFT set is the concise, matter-of-fact set built by
`make sft-data-concise` into `data/sft/concise.jsonl` (14,642 examples):

| source | rows | notes |
|---|---|---|
| [Dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | 12,156 | human-written, short; revision `bdd27f4d...` |
| [everyday-conversations](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) | 2,260 | short casual chat; revision `5feaf2fd...` |
| smol-magpie-ultra (filtered) | 210 | assistant answers <=120 tokens |
| curated IDK | 16 | explicit "I do not know." |

- Answers are capped at 120 tokens and total sequences at 1,000; every first user turn is
  prefixed with the one-sentence/factual instruction. `configs/sft-concise.toml` trains 3
  epochs and holds 200 out for validation; output `checkpoints/wiki-100M-sft-concise/`.
- **Legacy long-form** (not the default): `configs/sft.toml` + SmolTalk
  `smol-magpie-ultra` (68,257 rows; conversations >1024 skipped; 9,982/200 examples; output
  `checkpoints/wiki-100M-sft/`).

### 6.4 Training

- Initialize from `checkpoints/wiki-100M/last.pt` (weights only; fresh optimizer — the
  pretraining optimizer state is deliberately not reused).
- AdamW, peak LR 2e-5, 50-step warmup, cosine decay to 10%, **3 epochs**, batch 8,
  grad-accum 4, weight decay 0, grad clip 1.0, bf16 on CUDA.
- Right-pad with token 0 and label -1; the causal mask means real positions never attend to
  padding.
- Output: `checkpoints/wiki-100M-sft-concise/last.pt` and `log.csv` (assistant-token loss
  only). The legacy long-form run used 2 epochs and `wiki-100M-sft/`.

### 6.5 Inference

`wikilm-chat` renders the template every turn, keeps the conversation history, samples
(temperature 0.7, top-k 50, max 512 new tokens), and stops on `<|end|>` (id 3).
`make chat` uses `checkpoints/wiki-100M-sft-concise/last.pt` with the same instruction
prefix (`--instruction` overrides it); the legacy long-form checkpoint is
`checkpoints/wiki-100M-sft/`.

![SFT pipeline](images/sft.svg)

## 7. Design decisions & rejected alternatives

1. **Memmap uint16 token bins instead of streaming `datasets` at train time.** A training
   step never touches the hub or unpacks parquet; all I/O happens once in `prepare`.
   Cost: ~12 GB extra disk + one extra stage. Rationale: reproducibility and resume.
2. **Pin torch `2.14.1+cu126`, not the latest cu13 build.** cu126 needs driver ≥ 525;
   cu13.2 needs ≥ 605. The lower floor maximizes hardware compatibility (525 is the CUDA
   12 baseline). Cost: one minor version.
3. **Tied embeddings.** ~20% param saving; standard below 1B params.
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
