# wiki-LM design notes

These are my notes on how wiki-LM is put together and why. The README covers
the commands; `arch.md` walks through the model code block by block. This
file is the reasoning in between.

## 1. What this is

The goal is small: train a decoder-only language model from scratch, on a
single GPU, and end up with something that can chat. The first version was
100M parameters trained on English Wikipedia
(`wikimedia/wikipedia`, the `20231101.en` dump). Since then the code has
grown to cover four sizes, up to a 1.5B model that needs rented hardware, and
the training data has grown with it. The shape of the work has not changed:
download text, tokenize it, pack it into token files, train, then fine-tune
on conversations.

## 2. How the pieces fit together

![wiki-LM data and training pipeline](images/pipeline.svg)

Each step is its own command-line tool. A tool reads files from disk, does one
job, and writes its output back to disk. The next tool reads those files. There
are no servers and nothing passes data through memory from one stage to the
next, which means any stage can be stopped and rerun on its own.

## 3. Data

`make data` builds one of two corpora:

- `size=medium` (the default) builds `data/wiki-200M`, about 9.15B tokens,
  for the 200M model.
- `size=large` builds `data/wiki-650M`, about 34B tokens, shared by the 650M
  and the 1.5B. It reuses the Wikipedia and FineWeb-Edu token files from the
  medium build and adds the rest of the mix below. Everything is encoded with
  the same tokenizer, `data/wiki-200M/tokenizer.json`.

### 3.1 Fetch and clean: `wikilm-fetch`

Two datasets make up the medium corpus.

- **Wikipedia.** The Hugging Face dataset
  [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia),
  config `20231101.en`, pinned at revision
  `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`. That is 41 parquet shards,
  about 14 GB, which clean down to roughly 19 GB of JSONL with 6.08M
  documents in `data/sources/clean/`. The text comes pre-extracted from the
  official [Wikimedia dumps](https://dumps.wikimedia.org/enwiki/20231101/).
- **FineWeb-Edu.** [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu),
  config `sample-10BT`, pinned at revision
  `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`. I use the first 6 shards
  (about 13 GB), which land in `data/sources/clean-fineweb/`. FineWeb's files
  sit under `sample/10BT/` without a `<split>-` prefix, which is why `fetch`
  needs `--prefix` and `--no-split-filter` for this dataset.

Both go through the same download (resumable, via `hf_hub_download`) and the
same cleanup: collapse whitespace, drop documents under 200 characters, write
one JSON object per line. Each run writes a `manifest.json` recording the
repo, revision, and document and character counts.

The large corpus adds five more sources. OpenWebMath and Cosmopedia v2 are
parquet files with a `text` column. StarCoderData (Python only) uses
`content` and keeps its whitespace as is; it is gated, so you have to accept
the terms on the dataset page and run `hf auth login` once. The manpages
dataset is JSONL with a `messages` field, which gets flattened to plain text.
English Wikisource is parquet pinned at `20231201.en`. The fetcher handles
parquet, JSONL, and JSONL.GZ, with `--text-column` and
`--preserve-whitespace` for the odd cases.

`--max-shards N --limit-docs M` stops a fetch early. It is the same code
path, just on less data, which makes it handy for a quick check.

### 3.2 Tokenizer: `wikilm-tokenize`

The tokenizer is a byte-level BPE with a 32,768 vocabulary. It trains on a
sample of the cleaned text, 256 MB from each corpus (512 MB in total). Four
of the ids are special tokens, and their order matters because everything
downstream depends on it:

- `0`: `<|endoftext|>`, the document separator used in pretraining
- `1`: `<|user|>`
- `2`: `<|assistant|>`
- `3`: `<|end|>`, which ends an assistant turn (see §6)

The 200M and large corpora use this mixed tokenizer, written to
`data/wiki-200M/tokenizer.json`. The original 100M model used a
Wikipedia-only tokenizer at `data/wiki-100M/tokenizer.json`. I reuse the
mixed tokenizer for the large corpus instead of training a new one. Byte-level
BPE copes fine with code and maths, and a new tokenizer would invalidate the
200M corpus, its source token files, and the trained 200M checkpoint all at
once.

One hard rule follows from this: once the tokenizer exists, do not change the
special tokens. Doing so renumbers token ids, which quietly invalidates the
token files and any model trained on them.

### 3.3 Encoding: `wikilm-prepare`

Each source is encoded once, into its own folder under `data/sources/`
(`wiki`, `fineweb`, and for the large corpus `fineweb-xl`, `math`, `code`,
`unix`, `wikisource`, `cosmopedia`). Encoding runs in parallel across shards
(`--workers 8`) and is resumable: each shard leaves a done marker when it
finishes. If an output's `meta.json` already matches the input document
count and the tokenizer, the whole source is skipped.

Each source folder gets `train.bin` and `val.bin` as uint16 token arrays,
plus a `meta.json`. The first 5,000 documents of each source go to
validation. Uint16 storage only works while the vocabulary fits under
65,536 tokens, and the code checks that.

### 3.4 Mixing: `wikilm-mix`

Mixing joins the per-source train files together, capping how much of each
source is used. For the medium corpus the cap is 4.6B tokens per source
(`MIX_TOKENS` in the Makefile), which gives `data/wiki-200M/train.bin` at
about 9.15B tokens, split evenly between Wikipedia and FineWeb-Edu. The
validation file is the two per-source validation files joined together.
`data/wiki-200M/meta.json` records the total and per-source counts, and the
trainer checks the vocabulary size against it before starting.

During training, batches are random windows drawn from the mixed file, so the
two sources end up roughly even without any per-step balancing. Nothing is
duplicated within a source.

### 3.5 The large corpus

`make data size=large` adds FineWeb-Edu's larger sample (24 shards of
`sample-100BT`, about 18B tokens), OpenWebMath (16 shards, about 2B),
StarCoderData Python (12 shards, about 2B), manpages (about 0.01B), English
Wikisource (5 files, about 0.45B), and Cosmopedia v2 (12 shards, about 2B).
Together with Wikipedia that is about 34B tokens. The mixed token file is
built with per-source caps (`4.6B,25B,25B,2B,2B,0.1B,0.5B,2B`).

Building the large corpus never touches `data/wiki-200M` or its checkpoints.
The 650M model trains one pass over it: 258,000 steps at 131,072 tokens per
step is 33.8B tokens, about 49.5 tokens per parameter, which is a lot for a
model this size but in line with the smaller ones. The 1.5B trains for
231,000 steps (30.28B tokens, about 20 tokens per parameter); since the
corpus is bigger than that, every token it sees is new.

One detail worth knowing: the trainer memory-maps the token file
(`np.memmap` in `src/wikilm/data.py`) and samples random windows from it. The
corpus never has to fit in RAM, which is what makes a 34B-token file
manageable on a machine with 30 GB.

## 4. The model

![wiki-LM decoder architecture](images/model.svg)

`arch.md` explains each part as it appears in the code. All four sizes use
the same architecture; the table below is what changes. (The diagram and the
parameter count below it are for the 100M model.)

| size | config | dim | layers | heads / KV | ffn | params | output |
|---|---|---|---|---|---|---|---|
| small | `configs/wiki-100m.toml` | 768 | 12 | 12 / 4 | 2048 | ≈100.7M | `checkpoints/wiki-100M` |
| medium | `configs/wiki-200m.toml` | 1024 | 15 | 16 / 4 | 2816 | ≈202.7M | `checkpoints/wiki-200M` |
| large | `configs/wiki-650m.toml` | 1536 | 24 | 12 / 4 | 4224 | ≈683M | `checkpoints/wiki-650M` |
| massive | `configs/wiki-1.5b.toml` | 2048 | 32 | 16 / 4 | 5632 | ≈1.51B | `checkpoints/wiki-1.5B` |

Where the 100M parameters go:

| Component | Shape | Params |
|---|---|---|
| tok_emb (tied) | 32768 × 768 | 25,165,824 |
| per block | | |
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

The design choices are the usual ones for a small Llama-style model:

- **RMSNorm before each sub-block** (pre-norm, eps 1e-5). It keeps deep
  training stable and is a little cheaper than LayerNorm.
- **RoPE** with theta 10000, in the interleaved (GPT-NeoX) layout. Position
  is baked into the query and key vectors rather than added to the input.
- **Grouped-query attention.** In the 100M: 12 query heads share 4 key/value
  heads. That cuts the attention cost with, in practice, no real quality loss
  at this size.
- **SwiGLU feed-forward blocks.** 768 to 2048 and back, with the SiLU gating
  that gives SwiGLU its name.
- **Tied embeddings.** The output head reuses the input embedding matrix,
  which saves about 25M parameters on the 100M and is standard practice
  under a billion parameters. All sizes here tie them.
- **Causal attention through SDPA**
  (`scaled_dot_product_attention(is_causal=True)`). On CUDA this ends up on
  the FlashAttention backend.

## 5. Training

You pick the size with `make train size=small|medium|large|massive`
(`small` is the default). Every size trains at 131,072 tokens per step; the
configs just split those tokens into microbatches differently.

The 100M run is the reference setup:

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

The 200M run is the same recipe on the mixed corpus: 70,000 steps at lr 4e-4,
one pass over about 9.17B tokens. That is roughly 2.2 times the
Chinchilla-optimal amount for a 200M model (about 4.1B tokens, per Hoffmann
et al. 2022). Training small models long has turned out to be a cheap way to
get a lower loss, so I do it on purpose. It took about 56 hours and used 8-9
GB of VRAM. Output goes to `checkpoints/wiki-200M/`.

The 650M is the largest model I can run locally. It uses batch 8 with
16 accumulation steps (the same 131,072 tokens per step), 8-bit AdamW
optimizer states, and gradient checkpointing. A smoke run measured 14,483
tokens/second against 9,673 for batch 1 with fp32 AdamW, peaking at
11,739 MiB of GPU memory. Batch 16 was slower and heavier; batch 32 ran out
of memory. At that rate the full 258,000 steps take about 27 days.
`eval_batch_size=1` with `eval_steps=100` keeps validation on the same 100
windows the original batch-1 setup used, so val losses stay comparable.

The 1.5B needs rented hardware. It also uses 8-bit AdamW at batch 8 × 16.
Roughly speaking, fp32 weights and gradients take about 12 GB and the 8-bit
optimizer states about 3 GB, before activations. `make train size=massive`
checks for at least 40 GB free and refuses otherwise. One H100 with 80 GB
should finish in 7-9 days. If a smoke run on the rented box runs out of
memory, `batch=4` with 32 accumulation steps is the fallback, at the same
effective batch. Splitting one model across several GPUs would need
sharding code this repo does not have.

On the microbatch question: `batch_size` is the only knob that depends on
the GPU. `grad_accum` compensates so the effective batch
(`batch × accum × seq` = 131,072 tokens per step) stays the same everywhere,
and with it the total token budget. Only the wall-clock time changes.

| GPU VRAM | batch_size | grad_accum |
|---|---|---|
| 8 GB | 1 | 128 |
| 12 GB | 2 | 64 |
| 16 GB | 4 | 32 |
| 24 GB | 8 | 16 |
| 40–80 GB | 16–32 | 8–4 |

`eval_batch_size` (which defaults to `batch_size`) is what lets the training
microbatch grow without dragging the validation windows along with it. The
650M on 16 GB runs batch 8 × 16 with 8-bit AdamW and gradient checkpointing;
the 100M and 200M, which fit comfortably, run fp32 AdamW at 4 × 32. From the
command line, `make train ... batch=N` picks the microbatch and derives the
accumulation count from `tokens_per_step`; `accum=` overrides it directly and
`tps=` changes the tokens-per-step target.

The rest is fairly standard one-GPU practice: bf16 with the FlashAttention
backend, separate weight decay for 1-D and 2-D parameters, a
warmup-stable-decay schedule instead of cosine, gradient accumulation in
place of distributed training, `torch.compile`, and checkpoints that resume
cleanly. A finished `checkpoints/wiki-100M/last.pt` is the starting point
for the fine-tuning in §6.

## 6. Fine-tuning for chat (SFT)

A pretrained model continues text; it does not hold a conversation. The fix
here is a short second training pass on chat data. The model itself does not
change: same weights, same forward pass, same architecture as §4. What
changes is the data, the special tokens the tokenizer already reserves, and
which token positions count toward the loss.

### 6.1 The chat format

Conversations are rendered with the special tokens from §3.2:

```text
<|user|>{user text}<|assistant|>{assistant text}<|end|>
```

Turns pile up one after another in multi-turn conversations. `<|user|>` and
`<|assistant|>` are always inserted by the rendering code; the one token the
model has to learn to produce on its own is `<|end|>`, and it is also what
stops generation.

### 6.2 Which tokens get a loss

Only assistant text is supervised. Each conversation is rendered as above,
and the label for a position is the token id only if that position is
assistant content or the closing `<|end|>`. Everything else (user text,
markers, the prompt) gets label `-1`, which `CrossEntropyLoss` ignores. So
the model learns to answer and then stop, and is never trained to imitate
the user.

### 6.3 The data

Two datasets, both loaded in full by each config:

- [`HuggingFaceTB/smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk),
  the `smol-magpie-ultra` shards (6 parquet files, revision `5feaf2fd…`,
  Apache-2.0)
- [`HuggingFaceH4/ultrachat_200k`](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k),
  `train_sft` (3 shards, revision `8049631c…`, MIT)

Each config takes up to 150,000 conversations from each source into
`data/sft/raw/<name>/` and removes exact duplicates across the two sources
by hashing the message list. That is roughly ten times as much usable data
as the original single-shard recipe. A few rules keep the data clean:

- Conversations longer than `max_seq_len` are dropped, never truncated.
  Truncating would cut off the final `<|end|>` and teach the model to keep
  going instead of stopping.
- Only user and assistant roles are kept.
- Empty or invalid conversations are dropped.
- The data is shuffled with the config seed, and 1,000 conversations are
  held out for validation.

### 6.4 Training

Fine-tuning starts from the pretrained weights only. The pretraining
optimizer state is deliberately thrown away, since it was tuned for a
different data distribution and learning rate.

| size | config | base → out | batch × accum | peak LR |
|---|---|---|---|---|
| 100M | `configs/sft.toml` | `wiki-100M` → `wiki-100M-sft` | 8 × 4 | 2e-5 |
| 200M | `configs/sft-200m.toml` | `wiki-200M` → `wiki-200M-sft` | 4 × 8 | 2e-5 |
| 650M | `configs/sft-650m.toml` | `wiki-650M` → `wiki-650M-sft` | 2 × 16 | 2e-5 |
| 1.5B | `configs/sft-1.5b.toml` | `wiki-1.5B` → `wiki-1.5B-sft` | 8 × 4 | 1e-5 |

Every config trains at 32,768 tokens per step for 2 epochs, with a 100-step
warmup, cosine decay to 10% of the peak, no weight decay, gradient clipping
at 1.0, and bf16 on CUDA. The 650M and 1.5B use 8-bit AdamW; the 650M also
turns on gradient checkpointing so it fits in 16 GB. Sequences are padded on
the right with token 0 and label `-1`; because attention is causal, real
tokens never attend to the padding.

Run it with `make sft size=small|medium|large|massive` (default `small`)
and talk to the result with `make chat size=...`. The output is a
`last.pt` and a `log.csv` per model, for example
`checkpoints/wiki-100M-sft/last.pt`. The loss in that log only counts
assistant tokens, so it is not directly comparable to the pretraining loss.

### 6.5 Inference

`wikilm-chat` renders the same template every turn, keeps the history, and
samples with temperature 0.7 and top-k 50, up to 512 new tokens, stopping at
`<|end|>` (id 3).

![SFT pipeline](images/sft.svg)

## 7. Decisions I made, and why

1. **Token files on disk instead of streaming a dataset during training.**
   A training step never talks to the hub and never unpacks parquet; all of
   that happens once, in `prepare`. The cost is about 12 GB of extra disk
   and one more stage. The payoff is that training is reproducible and a
   restarted run reads exactly what the first attempt read.

2. **PyTorch 2.14.1 with CUDA 12.6, not the newest CUDA 13 build.** The cu126
   wheels need driver 525 or newer; the cu13.2 wheels need 605. Keeping the
   lower floor is worth one minor version, since it covers a lot more
   hardware.

3. **Tied embeddings everywhere.** Sharing the embedding matrix with the
   output head saves roughly a fifth of the parameters, which matters at
   these sizes. It is the common choice below a billion parameters, and I
   kept it for the 1.5B too.

4. **Train the small models long.** The 100M sees 5.9B tokens (about three
   times its Chinchilla-optimal amount) and the 200M sees about 9.15B unique
   tokens (about 2.3 times). For small models, extra epochs buy more quality
   per dollar than extra parameters do, which is also how the Llama 3 models
   were trained. The reference is Hoffmann et al., 2022.

5. **Warmup-stable-decay instead of cosine.** The learning rate stays
   constant for most of the run and only decays over the last 10%. That
   gives steady throughput and leaves a usable checkpoint at any point,
   which matters when a run lasts weeks.

6. **Train the tokenizer on this corpus.** A borrowed GPT-2 or tiktoken
   vocabulary would waste merges on text unlike anything here. A 512 MB
   sample was plenty to get a stable BPE that handles Wikipedia text well.

## 8. Invariants the code checks

Some of these are easy to break by accident, so the code refuses to run
rather than training on something subtly wrong:

- `meta.json.vocab_size` must equal the model's `vocab_size`, or `train.py`
  exits with an error.
- The vocabulary must stay under 65,536 tokens so it fits in the uint16
  token files, or `prepare.py` exits.
- Validation is always the first 5,000 documents in fixed shard order, so
  the split never drifts between runs.
- Checkpoints store both the PyTorch and NumPy RNG states, and are written
  to a temporary file and renamed into place, so an interrupted write cannot
  corrupt `last.pt`.
- The chat template in `sft.py` and `chat.py` must stay byte-for-byte
  identical. Changing it invalidates the chat model, just like changing the
  tokenizer's special tokens would.

## 9. Reproducibility

- The toolchain (uv binary, Python 3.12, wheel cache, virtualenv) lives
  inside the project directory. Nothing is installed globally.
- Dependency versions are specified in `pyproject.toml`; `uv.lock` is generated
  locally (by setup and by the Docker build) and is not committed. The Docker
  image builds on a digest-pinned base (`nvidia/cuda:12.8.1-cudnn-devel`).
- Datasets are pinned to git revisions (Wikipedia `b04c8d1c…`, FineWeb-Edu
  `87f09149…`), and each `manifest.json` records what was actually
  downloaded.
- Fixed split order, fixed seeds, and RNG state in every checkpoint make
  the training *method* reproducible on any CUDA GPU with driver 525 or
  newer. Bit-exact weights are only guaranteed on the same GPU, driver, and
  software stack. That is a property of how GPUs work, not something this
  project can fix.
