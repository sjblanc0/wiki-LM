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

# xlarge corpus additions: ~30B = wiki 4.6 + fineweb 4.55 + fineweb-xl ~17.1
# + math ~2 + code ~1.5 + manpages ~0.1. Caps are per source, in --in order.
FINEWEB_XL_SHARDS ?= 24
OPENWEBMATH_REV := fde8ef8de2300f5e778f56261843dab89f230815
MATH_SHARDS ?= 16
CODEPARROT_REV := 35a59fb025bc0a102f7d96eac09d145b896d487b
CODE_SHARDS ?= 6
MANPAGES_REV := 4e832639a9ec1156897467555ad1c39b8669471c
XL_MIX_TOKENS ?= 4600000000,25000000000,25000000000,2000000000,1500000000,100000000
WORKERS ?= 8
CONCISE_INSTRUCTION := Answer in one sentence, directly and factually. Do not repeat the question. If you are not sure, say you do not know.

# Training sizes: small 100M (default), medium 200M, xlarge 650M (local max).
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
TRAIN_CONFIG := configs/wiki-650m.toml
SAMPLE_CKPT := checkpoints/wiki-650M/last.pt
TOKENIZER := data-mix/tokenizer.json
else
$(error size must be 'small', 'medium', or 'xlarge')
endif

# `make data` defaults to the medium corpus; pass size=medium|xlarge explicitly.
ifeq ($(origin size),command line)
DATA_SIZE := $(size)
else
DATA_SIZE := medium
endif

.PHONY: setup fetch fetch-wiki fetch-fineweb fetch-fineweb-xl fetch-math fetch-code \
	fetch-unix tokenize prepare prepare-wiki prepare-fineweb prepare-fineweb-xl \
	prepare-math prepare-code prepare-unix mix mix-xlarge data data-medium data-xlarge \
	train sample sft sft-data-concise sft-concise chat-concise chat test smoke torch-check \
	docker-build docker-train clean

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

fetch-math:
	test -f data/clean-math/manifest.json || \
		$(UV) run wikilm-fetch --repo open-web-math/open-web-math --config openwebmath \
			--split train --prefix data/ --revision $(OPENWEBMATH_REV) \
			--max-shards $(MATH_SHARDS) --text-column text --out data/clean-math

fetch-code:
	test -f data/clean-code/manifest.json || \
		$(UV) run wikilm-fetch --repo codeparrot/codeparrot-clean --config codeparrot \
			--split train --prefix file- --no-split-filter --revision $(CODEPARROT_REV) \
			--format jsonl.gz --text-column content --preserve-whitespace \
			--max-shards $(CODE_SHARDS) --out data/clean-code

fetch-unix:
	test -f data/clean-unix/manifest.json || \
		$(UV) run wikilm-fetch --repo dougiefresh/manpages --config manpages \
			--split train --prefix train.jsonl --no-split-filter --revision $(MANPAGES_REV) \
			--format jsonl --text-column messages --preserve-whitespace \
			--out data/clean-unix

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

prepare-math:
	$(UV) run wikilm-prepare --in data/clean-math --out data/math \
		--tokenizer data-mix/tokenizer.json --workers $(WORKERS)

prepare-code:
	$(UV) run wikilm-prepare --in data/clean-code --out data/code \
		--tokenizer data-mix/tokenizer.json --workers $(WORKERS)

prepare-unix:
	$(UV) run wikilm-prepare --in data/clean-unix --out data/unix \
		--tokenizer data-mix/tokenizer.json --workers $(WORKERS)

mix:
	$(UV) run wikilm-mix --in data/wiki --in data/fineweb --out data-mix \
		--tokens $(MIX_TOKENS) --tokenizer data-mix/tokenizer.json

mix-xlarge:
	$(UV) run wikilm-mix --in data/wiki --in data/fineweb --in data/fineweb-xl \
		--in data/math --in data/code --in data/unix --out data-xlarge \
		--tokens $(XL_MIX_TOKENS) --tokenizer data-mix/tokenizer.json

data:
	@case "$(DATA_SIZE)" in \
		medium) $(MAKE) data-medium ;; \
		xlarge) $(MAKE) data-xlarge ;; \
		*) echo "data size must be 'medium' or 'xlarge'"; exit 1 ;; \
	esac

# data-mix is the corpus the medium model trains on; refuse while a run is active.
data-medium:
	@if pgrep -f '[w]ikilm-train --config' >/dev/null; then \
		echo "refusing: training is running; data-mix is in use"; exit 1; fi
	$(MAKE) fetch tokenize prepare

# data-xlarge is separate from data-mix and safe to build alongside training.
data-xlarge: fetch fetch-fineweb-xl fetch-math fetch-code fetch-unix \
	prepare-wiki prepare-fineweb prepare-fineweb-xl prepare-math prepare-code \
	prepare-unix mix-xlarge

train:
ifeq ($(size),xlarge)
	@mem=$$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1); \
	if [ "$${mem:-0}" -lt 14000 ]; then \
		echo "xlarge (650M) needs >= 14 GB free VRAM (found $${mem:-0} MB)"; \
		exit 1; \
	fi
endif
	$(UV) run wikilm-train --config $(TRAIN_CONFIG)

sample:
	$(UV) run wikilm-sample --ckpt $(SAMPLE_CKPT) \
		--tokenizer $(TOKENIZER) --prompt "The history of"

sft:
	$(UV) run wikilm-sft --config configs/sft.toml

sft-data-concise:
	$(UV) run wikilm-sft-data --out data/sft/concise.jsonl --tokenizer data/tokenizer.json --instruction "$(CONCISE_INSTRUCTION)"

sft-concise: sft-data-concise
	$(UV) run wikilm-sft --config configs/sft-concise.toml --source data/sft/concise.jsonl

chat-concise:
	$(UV) run wikilm-chat --ckpt checkpoints/wiki-100M-sft-concise/last.pt --tokenizer data/tokenizer.json --instruction "$(CONCISE_INSTRUCTION)"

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
	@echo "removing data/, data-xlarge/, checkpoints/, and caches (local toolchain kept)"
	rm -rf data data-xlarge checkpoints .cache .pytest_cache .ruff_cache .mypy_cache
	find src tests scripts -type d -name __pycache__ -prune -exec rm -rf {} +
	find src tests scripts -name '*.pyc' -delete
	@echo "clean done"
