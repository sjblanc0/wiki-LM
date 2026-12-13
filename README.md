# wiki-LM

Decoder-only language models trained from scratch on English Wikipedia, plus a
[`FineWeb-Edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) mix for the
200M variant and a larger mixed corpus for the 650M and 1.5B variants. Wikipedia is 41
parquet shards ≈ 14 GB → ~4.6B tokens; the 200M mix is ~9.15B; the shared large corpus
adds more FineWeb-Edu, OpenWebMath, StarCoderData Python, Unix manpages, English
Wikisource, and Cosmopedia v2 (~34B).

| corpus | source | revision | raw |
|---|---|---|---|
| Wikipedia | `wikimedia/wikipedia` `20231101.en` | `b04c8d1c…` | ≈14 GB |
| FineWeb-Edu | `HuggingFaceFW/fineweb-edu` `sample-10BT` | `87f09149...` | ≈13 GB |
| FineWeb-Edu (large) | `HuggingFaceFW/fineweb-edu` `sample-100BT` | `87f09149...` | 24 shards ≈52 GB |
| OpenWebMath | `open-web-math/open-web-math` | `fde8ef8d…` | 16 shards ≈3.8 GB (math) |
| StarCoderData (Python) | `bigcode/starcoderdata` `python` | `9fc30b57…` | 12 shards ≈4.7 GB (gated: accept terms) |
| manpages | `dougiefresh/manpages` | `4e832639…` | train.jsonl ≈37 MB (Unix docs) |
| English Wikisource | `wikimedia/wikisource` `20231201.en` | `f31a033f…` | 5 parquet ≈1.38 GB (public-domain texts) |
| Cosmopedia v2 | `HuggingFaceTB/smollm-corpus` `cosmopedia-v2` | `3ba9d605…` | 12 shards ≈14 GB (synthetic textbooks) |

Llama-style architecture: pre-norm RMSNorm, RoPE, GQA, SwiGLU, tied embeddings.

Data layout: `data/wiki-<model>/` is a self-contained corpus (`tokenizer.json`,
`train.bin`, `val.bin`, `meta.json`); shared downloads, cleaned text, and per-source
token bins live under `data/sources/`; SFT data is `data/sft/`. The large corpus
(`data/wiki-650M/`) is shared by the 650M and the 1.5B.

**Nothing is installed outside this directory.** The toolchain (uv binary, Python, wheel
cache, virtualenv) all live under the project; no system packages, no global pip/uv, no sudo.
Training: bf16 autocast + SDPA (FlashAttention backend), AdamW (fp32 fused, or 8-bit
states for the memory-bound 650M/1.5B runs; no weight decay on 1-D params), WSD LR
schedule, gradient clipping, accumulation, resumable checkpoints, deterministic
validation windows.

## Hardware

Runs on any CUDA GPU with driver ≥ 525 (Volta 2017+); the 4080 SUPER below is the reference
machine, not a requirement. `batch_size` is the only VRAM knob — see `configs/wiki-100m.toml`.

- Reference: RTX 4080 SUPER 16 GB, Ryzen 7 7800X3D, 30 GB RAM.
- **This host's NVIDIA kernel module is loaded but the userspace is purged** (`libcuda.so.1`,
  `nvidia-smi` missing), so `torch.cuda.is_available()` is `False` until fixed.
  Match the loaded 590.48.01 module without rebooting:
  `sudo apt install --reinstall libnvidia-compute-590 nvidia-utils-590`
  (or install the distro-recommended `nvidia-driver-620-open` and reboot).
- CPU is enough for `make test`, tokenization, and a tiny debug run.

## Reproducibility

Nothing is installed outside this directory:

| What | Where |
|---|---|
| uv binary | `.tools/uv` |
| Python 3.12 | `.python/` |
| wheel cache | `.uv-cache/` |
| virtualenv | `.venv/` |
| HF cache | `.cache/hf/` |
| dataset | `data/sources/raw/` + `data/sources/clean/` |
| checkpoints | `checkpoints/` |

- `uv.lock` pins every dependency (same file used by the Docker image).
- The dataset is pinned to git revision
  `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`; `data/sources/clean/manifest.json` records the
  shards, byte sizes, doc counts, and whether the download was complete.
- `Dockerfile` pins the CUDA base image by digest and runs `uv sync --frozen`.
- Splits are deterministic: first 5,000 cleaned docs → `val.bin`, rest → `train.bin`.
- Seeds: `torch.manual_seed(cfg.seed)`, NumPy RNG for window sampling, RNG state saved in
  checkpoints.

## Quickstart

```bash
make setup          # uv + python + venv, all local
make test           # synthetic end-to-end pipeline, CPU, seconds

make data size=medium   # 200M: Wikipedia + FineWeb-Edu (~9.15B tokens)
make data size=large   # 650M + 1.5B: + more FineWeb-Edu + math/code/manpages/wikisource/cosmopedia (~34B)
make train          # 100M (Wikipedia bins in data/wiki-100M)
make train size=medium   # 200M (data/wiki-200M)
make train size=large   # 650M (data/wiki-650M, batch 8, 8-bit AdamW)
make train size=massive  # 1.5B (data/wiki-650M, cloud-only, >= 40 GB VRAM)
make sample # generate from the latest checkpoint
make sft size=medium    # SFT (SmolTalk + UltraChat-200k) -> checkpoints/wiki-200M-sft
make chat size=medium   # chat with the 200M SFT (same size= for 650M / 1.5B)
```

For a different GPU, choose the training microbatch with `batch=`; `grad_accum` is
derived so the effective batch stays 131,072 tokens/step:

```bash
make train size=large batch=4    # 4 x 32
make train size=large batch=8    # 8 x 16 (16 GB default)
make train size=large batch=16   # 16 x 8 (more VRAM)
make train size=massive batch=16 # 16 x 8 on an 80 GB H100
```

`accum=` forces a specific accumulation; `tps=` changes the target tokens/step.
`eval_batch_size` in the config keeps the validation windows fixed when the training
microbatch changes.

`make fetch` is resumable at the file level: rerunning skips shards already in
`data/sources/raw/`. Use `--max-shards N --limit-docs M` on `wikilm-fetch` for a fast real-data
check (e.g. `--max-shards 1 --limit-docs 20000`).

`make data` defaults to the medium corpus. `size=large` adds the math/code/manpage/Wikisource/Cosmopedia
sources and writes `data/wiki-650M` separately. The medium build refuses while a training run
is active (it would overwrite `data/wiki-200M`); the large build does not touch `data/wiki-200M`.

## Cleanup
`make clean` removes `data/`, `checkpoints/`, and local caches (`.cache`,
`__pycache__`, `.pytest_cache`). `make clean style=intermediates` keeps only the final
models — every `checkpoints/*/last.pt` (pretrained + SFT), their `log.csv`, and each
corpus's `tokenizer.json` + `meta.json` — while removing step archives, obsolete model
copies, data sources/bins, SFT data, and caches (data must be rebuilt before training).
Both refuse while a wiki-LM data/training process is running. The local toolchain
(`.venv`, `.tools`, `.python`, `.uv-cache`) is left intact.

## Training budget

`configs/wiki-100m.toml` (default): 12 layers × 768 dim, 12 heads / 4 KV heads, 1024 ctx,
batch 4 × accum 32 = 131k tokens/step, 45k steps ≈ 5.9B tokens (~1.3 passes over 4.58B).

Measured ~18 h on the reference 4080 SUPER (~90k tok/s). Checkpoints every 1k steps;
`last.pt` resumes automatically. Disk: ~22 GB parquet + ~37 GB JSONL + ~18 GB
per-source bins + ~18 GB mixed.

**medium (200M).** `configs/wiki-200m.toml` (`make train size=medium`): 15 layers × 1024 dim,
16 / 4 KV heads, ffn 2816, **70k steps ≈ 9.17B tokens — one pass over the 50/50
Wikipedia + FineWeb-Edu mix**, lr 4e-4. That is ~2.2× the Chinchilla-optimal ~4.1B tokens
— deliberate, to minimize loss. ~56 h estimated, ~8–9 GB VRAM; output
`checkpoints/wiki-200M/`.

**large (650M, local max).** `configs/wiki-650m.toml` (`make train size=large`):
24 layers × 1536 dim, 12 / 4 KV heads, ffn 4224; batch 8 × accum 16 = 131k tok/step,
8-bit AdamW + gradient checkpointing. Measured 14,483 tok/s (1.50× the batch-1/fp32
baseline) and 11,739 MiB peak total VRAM; batch 16 is slower and batch 32 OOMs. `make data
size=large` builds `data/wiki-650M` (~34B: Wikipedia + FineWeb-Edu + OpenWebMath + ~2B
StarCoderData Python + manpages + English Wikisource + Cosmopedia v2); 258k steps = 33.8B
tokens (one pass), lr 3e-4; ~27.0 days at the measured rate. last.pt every 1k steps;
step archives every 20k (~13 files ≈ 105 GB).

**massive (1.5B, cloud-only).** `configs/wiki-1.5b.toml` (`make train size=massive`):
32 layers × 2048 dim, 16 / 4 KV heads, ffn 5632, ≈1.51B params; batch 8 × accum 16 =
131k tok/step, 8-bit AdamW. Trains the same `data/wiki-650M` as the 650M: 231k steps ≈
30.28B tokens, all unique (the ~34B corpus exceeds the budget), lr 1.5e-4 — 20.05
tok/param, at least the Chinchilla optimum (the smaller models are deliberately
overtrained). Needs ≥40 GB VRAM; `make train size=massive` refuses below 40 GB free.
Reference rented box: 1× H100 80 GB ≈ 7–9 days; fallback batch 4 × accum 32 if a cloud
smoke OOMs; 8× H100 would need FSDP, which is out of scope. last.pt every 1k steps;
step archives every 20k (~13 files ≈ 235 GB).

## Docker (optional)

```bash
docker build -t wikilm:local .
docker run --gpus all --rm -it \
  -v "$PWD/data:/work/data" -v "$PWD/checkpoints:/work/checkpoints" \
  wikilm:local uv run wikilm-train --config configs/wiki-100m.toml
```

The image needs the NVIDIA container toolkit on the host (and a working driver).

## Not included

KV-cache sampling, multi-GPU/sharding, FP8, muP, FlashAttention-3, dedup beyond the
source dataset, and held-out benchmark suites. Validation is loss/perplexity plus samples.
