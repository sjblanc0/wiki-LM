# wiki-LM

Decoder-only language models trained from scratch on English Wikipedia, plus a
[`FineWeb-Edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) mix for the
200M variant. Wikipedia is 41 parquet shards ≈ 14 GB → ~4.6B tokens; the 200M mix is
~9.2B unique tokens.

| corpus | source | revision | raw |
|---|---|---|---|
| Wikipedia | `wikimedia/wikipedia` `20231101.en` | `b04c8d1c…` | ≈14 GB |
| FineWeb-Edu | `HuggingFaceFW/fineweb-edu` `sample-10BT` | `87f09149...` | ≈13 GB |

Llama-style architecture: pre-norm RMSNorm, RoPE, GQA, SwiGLU, tied embeddings.

**Nothing is installed outside this directory.** The toolchain (uv binary, Python, wheel
cache, virtualenv) all live under the project; no system packages, no global pip/uv, no sudo.
Training: bf16 autocast + SDPA (FlashAttention backend), AdamW (no weight decay on 1-D
params), WSD LR schedule, gradient clipping, accumulation, resumable checkpoints,
deterministic validation windows.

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
| dataset | `data/raw/` + `data/clean/` |
| checkpoints | `checkpoints/` |

- `uv.lock` pins every dependency (same file used by the Docker image).
- The dataset is pinned to git revision
  `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`; `data/clean/manifest.json` records the
  shards, byte sizes, doc counts, and whether the download was complete.
- `Dockerfile` pins the CUDA base image by digest and runs `uv sync --frozen`.
- Splits are deterministic: first 5,000 cleaned docs → `val.bin`, rest → `train.bin`.
- Seeds: `torch.manual_seed(cfg.seed)`, NumPy RNG for window sampling, RNG state saved in
  checkpoints.

## Quickstart

```bash
make setup          # uv + python + venv, all local
make test           # synthetic end-to-end pipeline, CPU, seconds

make fetch          # Wikipedia + FineWeb-Edu (~25 GB raw)
make tokenize       # mixed 512 MB byte-BPE → data-mix/tokenizer.json
make prepare        # per-source bins + data-mix (~9.2B tokens)
make train          # 100M (Wikipedia bins in data/)
make train size=medium   # 200M (mixed bins in data-mix/)
make train size=xlarge   # 1.5B, cloud-only (run data-xl first; >=40GB)
make sample # generate from the latest checkpoint
```

`make fetch` is resumable at the file level: rerunning skips shards already in
`data/raw/`. Use `--max-shards N --limit-docs M` on `wikilm-fetch` for a fast real-data
check (e.g. `--max-shards 1 --limit-docs 20000`).

## Cleanup
`make clean` removes `data/`, `checkpoints/`, and local caches (`.cache`,
`__pycache__`, `.pytest_cache`). It refuses while a wiki-LM data/training process is
running. The local toolchain (`.venv`, `.tools`, `.python`, `.uv-cache`) is left intact.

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

**xlarge (1.5B, cloud-only).** `configs/wiki-1.5b.toml` (`make train size=xlarge`).
Needs ~30B tokens: `make data-xl` builds ~29.6B from 36 FineWeb-Edu `sample-100BT`
shards + Wikipedia (separate from `data-mix`); 226k steps. Full AdamW needs ~24 GB for
params + grads + optimizer before activations, so the 16 GB 4080 cannot run it (the
Makefile refuses below 40 GB). ~18 GB per checkpoint at 10k-step intervals.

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
