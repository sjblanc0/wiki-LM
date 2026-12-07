SHELL := /bin/bash
ROOT := $(CURDIR)
UV := $(ROOT)/.tools/uv
export UV_PYTHON_INSTALL_DIR := $(ROOT)/.python
export UV_CACHE_DIR := $(ROOT)/.uv-cache
export HF_HOME := $(ROOT)/.cache/hf
export TOKENIZERS_PARALLELISM := false

# Pinned dataset revisions.
REV := b04c8d1ceb2f5cd4588862100d08de323dccfbaa
FINEWEB_REV := 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9
FINEWEB_SHARDS ?= 6
MIX_TOKENS ?= 4600000000
FINEWEB_XL_SHARDS ?= 36
XL_TOKENS ?= 25000000000
WORKERS ?= 8

# Training size: small (100M, default), medium (200M), xlarge (1.5B, cloud-only).
size ?= small
ifeq ($(size),small)
TRAIN_CONFIG := configs/wiki-100m.toml
SAMPLE_CKPT := checkpoints/wiki-100M/last.pt
TOKENIZER := data/tokenizer.json
else ifeq ($(size),medium)
TRAIN_CONFIG := configs/wiki-200m.toml
SAMPLE_CKPT := checkpoints/wiki-200M/last.pt
TOKENIZER := data-mix/tokenizer.json
else ifeq ($(size),xlarge)
TRAIN_CONFIG := configs/wiki-1.5b.toml
SAMPLE_CKPT := checkpoints/wiki-1.5B/last.pt
TOKENIZER := data-mix/tokenizer.json
else
$(error size must be 'small', 'medium', or 'xlarge')
endif

.PHONY: setup fetch fetch-wiki fetch-fineweb fetch-fineweb-xl tokenize prepare \
	prepare-wiki prepare-fineweb prepare-fineweb-xl mix mix-xl data data-xl \
	train sample sft chat test smoke torch-check docker-build docker-train clean

setup:
	bash scripts/setup.sh

fetch: fetch-wiki fetch-fineweb

fetch-wiki:
	test -f data/clean/manifest.json || \
		$(UV) run wikilm-fetch --revision $(REV) --out data/clean

fetch-fineweb:
	test -f data/clean-fineweb/manifest.json || \
		$(UV) run wikilm-fetch --repo HuggingFaceFW/fineweb-edu --config sample-10BT \
			--prefix sample/10BT/ --no-split-filter --revision $(FINEWEB_REV) \
			--max-shards $(FINEWEB_SHARDS) --out data/clean-fineweb

fetch-fineweb-xl:
	test -f data/clean-fineweb-xl/manifest.json || \
		$(UV) run wikilm-fetch --repo HuggingFaceFW/fineweb-edu --config sample-100BT \
			--prefix sample/100BT/ --no-split-filter --revision $(FINEWEB_REV) \
			--max-shards $(FINEWEB_XL_SHARDS) --out data/clean-fineweb-xl

tokenize:
	$(UV) run wikilm-tokenize --in data/clean --in data/clean-fineweb \
		--out data-mix --vocab-size 32768

prepare: prepare-wiki prepare-fineweb mix

prepare-wiki:
	$(UV) run wikilm-prepare --in data/clean --out data/wiki \
		--tokenizer data-mix/tokenizer.json --workers $(WORKERS)

prepare-fineweb:
	$(UV) run wikilm-prepare --in data/clean-fineweb --out data/fineweb \
		--tokenizer data-mix/tokenizer.json --workers $(WORKERS)

prepare-fineweb-xl:
	$(UV) run wikilm-prepare --in data/clean-fineweb-xl --out data/fineweb-xl \
		--tokenizer data-mix/tokenizer.json --workers $(WORKERS)

mix:
	$(UV) run wikilm-mix --in data/wiki --in data/fineweb --out data-mix \
		--tokens $(MIX_TOKENS) --tokenizer data-mix/tokenizer.json

mix-xl:
	$(UV) run wikilm-mix --in data/wiki --in data/fineweb-xl --out data-xl \
		--tokens $(XL_TOKENS) --tokenizer data-mix/tokenizer.json

data: fetch tokenize prepare

# ~30B-token corpus for the 1.5B xlarge (separate from data-mix, which the medium run uses).
data-xl: prepare-wiki fetch-fineweb-xl prepare-fineweb-xl mix-xl

train:
ifeq ($(size),xlarge)
	@mem=$$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1); \
	if [ "$${mem:-0}" -lt 40000 ]; then \
		echo "xlarge needs >= 40 GB VRAM (found $${mem:-0} MB); use a cloud GPU"; \
		exit 1; \
	fi
endif
	$(UV) run wikilm-train --config $(TRAIN_CONFIG)

sample:
	$(UV) run wikilm-sample --ckpt $(SAMPLE_CKPT) \
		--tokenizer $(TOKENIZER) --prompt "The history of"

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

# Remove generated data, checkpoints, and caches. Keeps the local toolchain
# (.tools/.python/.uv-cache/.venv) so `make setup` is not required afterwards.
# Refuses while a wiki-LM process is running.
clean:
	@if pgrep -f '[w]ikilm-(train|fetch|prepare|mix|tokenize|sft|chat|sample)' >/dev/null; then \
		echo "refusing to clean: a wiki-LM data/training process is running"; exit 1; fi
	@echo "removing data/, checkpoints/, and caches (local toolchain kept)"
	rm -rf data checkpoints .cache .pytest_cache .ruff_cache .mypy_cache
	find src tests scripts -type d -name __pycache__ -prune -exec rm -rf {} +
	find src tests scripts -name '*.pyc' -delete
	@echo "clean done"
