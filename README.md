<p align="center">
  <img src="docs/images/banner.png" alt="Wiki-LM" width="720">
</p>

# wiki-LM

wiki-LM is a small language model I train from scratch. It models a Llama-style
decoder (RMSNorm, RoPE, grouped-query attention, SwiGLU, tied embeddings). It
started as a 100M model trained on Wikipedia only. I later added larger sizes
and a wider mix of training text, so there are now four variants. They all
share the same code; only the config changes.

| size | params | training data | tokens | steps |
|---|---|---|---:|---:|
| small | ~100M | Wikipedia | ~4.6B | 45,000 |
| medium | ~200M | Wikipedia + FineWeb-Edu | ~9.15B | 70,000 |
| large | ~650M | the big mix below (~34B) | 33.8B | 258,000 |
| massive | ~1.5B | same big mix | 30.28B | 231,000 |

The 650M and 1.5B models train on the same corpus. It is a mix of:

- Wikipedia, about 4.6B tokens
- FineWeb-Edu, in two chunks: a smaller sample for the 200M model and more of
  it for the larger ones
- OpenWebMath and StarCoderData (Python code)
- Unix manpages, English Wikisource, and Cosmopedia v2 (synthetic textbooks)

Exact dataset revisions and download sizes are in the table in
`docs/design.md` §3.1, and in the Makefile.

## Running it

Prerequisites are minimal: `make` and, for training, a CUDA GPU. Setup puts
everything inside this folder (`.tools/`, `.python/`, `.venv/`, caches), so
nothing is installed system-wide and there is no need for `pip` or `sudo`.

```bash
make setup              # local uv + Python + venv, idempotent
make test               # quick CPU test of the whole pipeline
```

Build the data, then train:

```bash
make data size=medium   # 200M corpus: Wikipedia + FineWeb-Edu (~9.15B tokens)
make data size=large    # big corpus for 650M/1.5B (~34B tokens)

make train              # 100M
make train size=medium  # 200M
make train size=large   # 650M
make train size=massive # 1.5B, needs a big GPU (see below)
```

After pretraining, fine-tune for chat and talk to the result:

```bash
make sft size=medium    # SmolTalk + UltraChat-200k -> checkpoints/wiki-200M-sft
make chat size=medium   # same size= flag for large and massive
make sample             # just generate text from the latest checkpoint
```

`make data` with no `size=` builds the medium corpus. The medium build will
not run while training is active, since it would overwrite `data/wiki-200M`.
The large build writes to `data/wiki-650M` and leaves the 200M corpus alone,
so it is safe to build it alongside a run.

Fetching is resumable: if a shard is already in `data/sources/raw/`, it is
skipped. For a quick check against real data,
`wikilm-fetch --max-shards 1 --limit-docs 20000` downloads and cleans just a
slice of a dataset.

## Hardware and batch size

I develop on an RTX 4080 SUPER (16 GB) with a Ryzen 7 7800X3D and 30 GB of
RAM, but that is not a requirement. Any CUDA GPU with driver 525 or newer
should work. CPU is enough for the tests, tokenizing, and small debug runs.

The one setting you may need to change is the training microbatch. To keep
runs comparable across machines, I hold the effective batch fixed at 131,072
tokens per step and change how those tokens are split up:

```bash
make train size=large batch=4    # 4 sequences at a time, 32 accumulation steps
make train size=large batch=8    # 8 at a time, 16 steps (the 16 GB default)
make train size=large batch=16   # 16 at a time, 8 steps (needs more VRAM)
make train size=massive batch=16 # on an 80 GB H100, say
```

`batch=` sets the microbatch and derives the accumulation count. `accum=`
forces a count of your own, and `tps=` changes the tokens-per-step target
instead. The config also has `eval_batch_size`, which fixes which validation
windows are used, so changing the training batch does not quietly change the
validation set.

## The runs

All runs use bf16 autocast and SDPA attention. The optimizer is AdamW with no
weight decay on 1-D parameters, the learning rate follows a warmup / constant
/ decay schedule, gradients are clipped and accumulated, and checkpoints can
be resumed. Validation windows are fixed, so val loss is comparable from run
to run. Where memory is tight (650M and 1.5B) I use 8-bit optimizer states;
the smaller models use fused fp32 AdamW.

**100M.** `configs/wiki-100m.toml`: 12 layers of width 768, about 5.9B tokens
seen over 45,000 steps. On my machine this took about 18 hours (around
90k tokens/second). Checkpoints land every 1,000 steps and `last.pt` picks up
where a stopped run left off.

**200M.** `configs/wiki-200m.toml`: 15 layers of width 1024, 70,000 steps,
about 9.17B tokens - one pass over a 50/50 Wikipedia and FineWeb-Edu mix. That
is roughly double the Chinchilla-optimal amount for a model this size. I
train that long on purpose because it gives a lower loss; the run took about
two days and used 8-9 GB of VRAM. Output is `checkpoints/wiki-200M/`.

**650M.** `configs/wiki-650m.toml`: 24 layers of width 1536, 258,000 steps,
33.8B tokens, again one pass over the corpus. This is the biggest model that
fits comfortably on my 16 GB card. With batch 8, 8-bit AdamW, and gradient
checkpointing it measured about 14,500 tokens/second and peaked at
11,739 MiB, so a full run is roughly 27 days. Batch 16 was a little slower
and used more memory; batch 32 ran out. `last.pt` is rewritten every 1,000
steps and a full archive is kept every 20,000 steps (about 13 files, 105 GB
total), so an interruption loses at most about an hour or two.

**1.5B.** `configs/wiki-1.5b.toml`: 32 layers of width 2048, 231,000 steps,
30.28B tokens from the same big corpus, which works out to about 20
tokens per parameter. This one does not fit on my card, even with 8-bit
optimizer states, so it is meant for rented hardware. `make train
size=massive` refuses to start with less than 40 GB of free VRAM. A single
H100 with 80 GB should do it in roughly a week; if a quick smoke run runs out
of memory there, drop to `batch=4`.

## Reproducibility

Everything the build and training need lives in this directory:

| What | Where |
|---|---|
| uv binary | `.tools/uv` |
| Python 3.12 | `.python/` |
| wheel cache | `.uv-cache/` |
| virtualenv | `.venv/` |
| Hugging Face cache | `.cache/hf/` |
| dataset | `data/sources/raw/` and `data/sources/clean/` |
| checkpoints | `checkpoints/` |

Dependency versions are specified in `pyproject.toml`. `uv.lock` is generated
locally by setup (and by the Docker build) and is not committed.
Dataset revisions are pinned too, and `data/sources/clean/manifest.json`
records what was downloaded. The train/val split is deterministic (the first
5,000 cleaned documents go to validation), seeds are fixed in the configs,
and checkpoints store the RNG state, so a run can be stopped and resumed.

## Cleanup

`make clean` deletes `data/`, `checkpoints/`, and the local caches.
`make clean style=intermediates` is gentler: it keeps each model's final
`last.pt`, its `log.csv`, and each corpus's `tokenizer.json` and `meta.json`,
and removes step archives, old model copies, source data, SFT data, and
caches. You would need to rebuild the data before training again. Both forms
refuse to run while a training or data process is active, and both leave the
local toolchain (`.venv`, `.tools`, `.python`, `.uv-cache`) in place.

## Docker

```bash
docker build -t wikilm:local .
docker run --gpus all --rm -it \
  -v "$PWD/data:/work/data" -v "$PWD/checkpoints:/work/checkpoints" \
  wikilm:local uv run wikilm-train --config configs/wiki-100m.toml
```

You will need the NVIDIA container toolkit on the host, plus a working
driver.

## License and assets

The code in this repo is for personal use. The banner uses the
[Wikipedia logo](https://commons.wikimedia.org/wiki/File:Wikipedia-logo-v2.svg),
which is a trademark of the Wikimedia Foundation. All use is under the
Wikimedia Foundation's terms.
