SHELL := /bin/bash
ROOT := $(CURDIR)
UV := $(ROOT)/.tools/uv
export UV_PYTHON_INSTALL_DIR := $(ROOT)/.python
export UV_CACHE_DIR := $(ROOT)/.uv-cache
export HF_HOME := $(ROOT)/.cache/hf
export TOKENIZERS_PARALLELISM := false

# Pinned dataset revision (English Wikipedia dump 20231101).
REV := b04c8d1ceb2f5cd4588862100d08de323dccfbaa
WORKERS ?= 8

# Training size: `make train size=small` (100M, default) or `size=large` (200M).
size ?= small
ifeq ($(size),small)
TRAIN_CONFIG := configs/wiki-100m.toml
SAMPLE_CKPT := checkpoints/wiki-100M/last.pt
else ifeq ($(size),large)
TRAIN_CONFIG := configs/wiki-200m.toml
SAMPLE_CKPT := checkpoints/wiki-200M/last.pt
else
$(error size must be 'small' or 'large')
endif

.PHONY: setup fetch tokenize prepare data train sample sft chat test smoke torch-check docker-build docker-train

setup:
	bash scripts/setup.sh

fetch:
	$(UV) run wikilm-fetch --revision $(REV) --out data/clean

tokenize:
	$(UV) run wikilm-tokenize --in data/clean --out data --vocab-size 32768

prepare:
	$(UV) run wikilm-prepare --in data/clean --out data --tokenizer data/tokenizer.json \
		--workers $(WORKERS)

data: fetch tokenize prepare

train:
	$(UV) run wikilm-train --config $(TRAIN_CONFIG)

sample:
	$(UV) run wikilm-sample --ckpt $(SAMPLE_CKPT) \
		--tokenizer data/tokenizer.json --prompt "The history of"

sft:
	$(UV) run wikilm-sft --config configs/sft.toml

chat:
	$(UV) run wikilm-chat --ckpt checkpoints/wiki-100M-sft/last.pt \
		--tokenizer data/tokenizer.json

test:
	$(UV) run pytest -q

smoke:
	$(UV) run wikilm-train --config configs/smoke-32k.toml --device cpu

torch-check:
	$(UV) run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

docker-build:
	docker build -t wikilm:local .

docker-train:
	docker run --gpus all --rm -it \
		-v "$(ROOT)/data:/work/data" \
		-v "$(ROOT)/checkpoints:/work/checkpoints" \
		wikilm:local uv run wikilm-train --config $(TRAIN_CONFIG)
