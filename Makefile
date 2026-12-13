SHELL := /bin/bash
ROOT := $(CURDIR)
UV := $(ROOT)/.tools/uv
export UV_PYTHON_INSTALL_DIR := $(ROOT)/.python
export UV_CACHE_DIR := $(ROOT)/.uv-cache
export HF_HOME := $(ROOT)/.cache/hf
export TOKENIZERS_PARALLELISM := false
export PYTORCH_CUDA_ALLOC_CONF := expandable_segments:True

# Pinned dataset revisions.
REV := b04c8d1ceb2f5cd4588862100d08de323dccfbaa
FINEWEB_REV := 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9
FINEWEB_SHARDS ?= 6
MIX_TOKENS ?= 4600000000

# large corpus additions: ~34B = wiki 4.6 + fineweb 4.55 + fineweb-xl ~18.2
# + math ~2 + code ~2 + manpages ~0.01 + wikisource ~0.45 + cosmopedia ~2.
# Caps per source, in --in order.
FINEWEB_XL_SHARDS ?= 24
OPENWEBMATH_REV := fde8ef8de2300f5e778f56261843dab89f230815
MATH_SHARDS ?= 16
STARCODER_REV := 9fc30b578cedaec69e47302df72cf00feed7c8c4
STARCODER_SHARDS ?= 12
SMOLLM_REV := 3ba9d605774198c5868892d7a8deda78031a781f
COSMOPEDIA_SHARDS ?= 12
MANPAGES_REV := 4e832639a9ec1156897467555ad1c39b8669471c
WIKISOURCE_REV := f31a033f5f3d2107b3e864e578710df104a00baa
XL_MIX_TOKENS ?= 4600000000,25000000000,25000000000,2000000000,2000000000,100000000,500000000,2000000000
WORKERS ?= 8

# Layout: data/wiki-<model>/ is a self-contained corpus (tokenizer.json +
# train.bin/val.bin/meta.json); shared downloads, cleaned text and per-source token
# bins live in data/sources/; SFT data is data/sft/.
# Training sizes: small 100M (default), medium 200M, large 650M (local max),
# massive 1.5B (cloud-only, >= 40 GB VRAM).
size ?= small
ifeq ($(size),small)
TRAIN_CONFIG := configs/wiki-100m.toml
SAMPLE_CKPT := checkpoints/wiki-100M/last.pt
TOKENIZER := data/wiki-100M/tokenizer.json
SFT_CONFIG := configs/sft.toml
CHAT_CKPT := checkpoints/wiki-100M-sft/last.pt
CHAT_TOKENIZER := data/wiki-100M/tokenizer.json
else ifeq ($(size),medium)
TRAIN_CONFIG := configs/wiki-200m.toml
SAMPLE_CKPT := checkpoints/wiki-200M/last.pt
TOKENIZER := data/wiki-200M/tokenizer.json
SFT_CONFIG := configs/sft-200m.toml
CHAT_CKPT := checkpoints/wiki-200M-sft/last.pt
CHAT_TOKENIZER := data/wiki-200M/tokenizer.json
else ifeq ($(size),large)
TRAIN_CONFIG := configs/wiki-650m.toml
SAMPLE_CKPT := checkpoints/wiki-650M/last.pt
TOKENIZER := data/wiki-650M/tokenizer.json
SFT_CONFIG := configs/sft-650m.toml
CHAT_CKPT := checkpoints/wiki-650M-sft/last.pt
CHAT_TOKENIZER := data/wiki-650M/tokenizer.json
else ifeq ($(size),massive)
TRAIN_CONFIG := configs/wiki-1.5b.toml
SAMPLE_CKPT := checkpoints/wiki-1.5B/last.pt
TOKENIZER := data/wiki-650M/tokenizer.json
SFT_CONFIG := configs/sft-1.5b.toml
CHAT_CKPT := checkpoints/wiki-1.5B-sft/last.pt
CHAT_TOKENIZER := data/wiki-650M/tokenizer.json
else
$(error size must be 'small', 'medium', 'large', or 'massive')
endif

# Hardware tuning: `make train size=large batch=8` selects the training microbatch
# and derives grad_accum so tokens/step stays at 131,072. `accum=` forces a specific
# accumulation; `tps=` changes the target tokens/step.
batch ?=
accum ?=
tps ?=
TRAIN_ARGS := $(if $(batch),--batch-size $(batch),) $(if $(accum),--grad-accum $(accum),) $(if $(tps),--tokens-per-step $(tps),)

# `make data` defaults to the medium corpus; pass size=medium|large explicitly.
# The small/100M corpus is the frozen Wikipedia-only build in data/wiki-100M.
ifeq ($(origin size),command line)
DATA_SIZE := $(size)
else
DATA_SIZE := medium
endif

.PHONY: setup fetch fetch-wiki fetch-fineweb fetch-fineweb-xl fetch-math fetch-code \
	fetch-unix fetch-wikisource fetch-cosmopedia check-medium-tokenizer tokenize \
	prepare prepare-wiki prepare-fineweb prepare-fineweb-xl prepare-math prepare-code \
	prepare-unix prepare-wikisource prepare-cosmopedia mix mix-large data data-medium \
	data-large train sample sft chat test smoke torch-check docker-build docker-train \
	clean

setup:
	bash scripts/setup.sh

fetch: fetch-wiki fetch-fineweb

fetch-wiki:
	test -f data/sources/clean/manifest.json || \
		$(UV) run wikilm-fetch --revision $(REV) --out data/sources/clean

fetch-fineweb:
	test -f data/sources/clean-fineweb/manifest.json || \
		$(UV) run wikilm-fetch --repo HuggingFaceFW/fineweb-edu --config sample-10BT \
			--prefix sample/10BT/ --no-split-filter --revision $(FINEWEB_REV) \
			--max-shards $(FINEWEB_SHARDS) --out data/sources/clean-fineweb

fetch-fineweb-xl:
	test -f data/sources/clean-fineweb-xl/manifest.json || \
		$(UV) run wikilm-fetch --repo HuggingFaceFW/fineweb-edu --config sample-100BT \
			--prefix sample/100BT/ --no-split-filter --revision $(FINEWEB_REV) \
			--max-shards $(FINEWEB_XL_SHARDS) --out data/sources/clean-fineweb-xl

fetch-math:
	test -f data/sources/clean-math/manifest.json || \
		$(UV) run wikilm-fetch --repo open-web-math/open-web-math --config openwebmath \
			--split train --prefix data/ --revision $(OPENWEBMATH_REV) \
			--max-shards $(MATH_SHARDS) --text-column text --out data/sources/clean-math

# StarCoderData is gated: accept the terms at
# https://huggingface.co/datasets/bigcode/starcoderdata and `hf auth login` once.
# StarCoder's per-file quality filters replace the old codeparrot-clean scrape.
fetch-code:
	test -f data/sources/clean-code/manifest.json || \
		$(UV) run wikilm-fetch --repo bigcode/starcoderdata --config python \
			--split train --prefix python/ --revision $(STARCODER_REV) \
			--format parquet --text-column content --preserve-whitespace \
			--max-shards $(STARCODER_SHARDS) --out data/sources/clean-code

fetch-unix:
	test -f data/sources/clean-unix/manifest.json || \
		$(UV) run wikilm-fetch --repo dougiefresh/manpages --config manpages \
			--split train --prefix train.jsonl --no-split-filter --revision $(MANPAGES_REV) \
			--format jsonl --text-column messages --preserve-whitespace \
			--out data/sources/clean-unix

fetch-wikisource:
	test -f data/sources/clean-wikisource/manifest.json || \
		$(UV) run wikilm-fetch --repo wikimedia/wikisource --config 20231201.en \
			--split train --prefix 20231201.en/ --revision $(WIKISOURCE_REV) \
			--text-column text --out data/sources/clean-wikisource

fetch-cosmopedia:
	test -f data/sources/clean-cosmopedia/manifest.json || \
		$(UV) run wikilm-fetch --repo HuggingFaceTB/smollm-corpus --config cosmopedia-v2 \
			--split train --prefix cosmopedia-v2/ --revision $(SMOLLM_REV) \
			--max-shards $(COSMOPEDIA_SHARDS) --text-column text \
			--out data/sources/clean-cosmopedia

# The mixed tokenizer is trained once, with the medium build; the large corpus
# reuses it (retraining would renumber ids and invalidate data/wiki-200M + the 200M
# checkpoint), so data-large only checks that it exists.
check-medium-tokenizer:
	@test -f data/wiki-200M/tokenizer.json || { \
		echo "data/wiki-200M/tokenizer.json missing; run 'make data size=medium' first"; exit 1; }

tokenize:
	$(UV) run wikilm-tokenize --in data/sources/clean --in data/sources/clean-fineweb \
		--out data/wiki-200M --vocab-size 32768

prepare: prepare-wiki prepare-fineweb mix

prepare-wiki:
	$(UV) run wikilm-prepare --in data/sources/clean --out data/sources/wiki \
		--tokenizer data/wiki-200M/tokenizer.json --workers $(WORKERS)

prepare-fineweb:
	$(UV) run wikilm-prepare --in data/sources/clean-fineweb --out data/sources/fineweb \
		--tokenizer data/wiki-200M/tokenizer.json --workers $(WORKERS)

prepare-fineweb-xl:
	$(UV) run wikilm-prepare --in data/sources/clean-fineweb-xl --out data/sources/fineweb-xl \
		--tokenizer data/wiki-200M/tokenizer.json --workers $(WORKERS)

prepare-math:
	$(UV) run wikilm-prepare --in data/sources/clean-math --out data/sources/math \
		--tokenizer data/wiki-200M/tokenizer.json --workers $(WORKERS)

prepare-code:
	$(UV) run wikilm-prepare --in data/sources/clean-code --out data/sources/code \
		--tokenizer data/wiki-200M/tokenizer.json --workers $(WORKERS)

prepare-unix:
	$(UV) run wikilm-prepare --in data/sources/clean-unix --out data/sources/unix \
		--tokenizer data/wiki-200M/tokenizer.json --workers $(WORKERS)

prepare-wikisource:
	$(UV) run wikilm-prepare --in data/sources/clean-wikisource --out data/sources/wikisource \
		--tokenizer data/wiki-200M/tokenizer.json --workers $(WORKERS)

prepare-cosmopedia:
	$(UV) run wikilm-prepare --in data/sources/clean-cosmopedia --out data/sources/cosmopedia \
		--tokenizer data/wiki-200M/tokenizer.json --workers $(WORKERS)

mix:
	$(UV) run wikilm-mix --in data/sources/wiki --in data/sources/fineweb --out data/wiki-200M \
		--tokens $(MIX_TOKENS) --tokenizer data/wiki-200M/tokenizer.json

# The large corpus is shared by the 650M and the 1.5B (massive); it carries its own
# tokenizer copy so the corpus dir is self-contained.
mix-large:
	@mkdir -p data/wiki-650M
	cp data/wiki-200M/tokenizer.json data/wiki-650M/tokenizer.json
	$(UV) run wikilm-mix --in data/sources/wiki --in data/sources/fineweb \
		--in data/sources/fineweb-xl --in data/sources/math --in data/sources/code \
		--in data/sources/unix --in data/sources/wikisource --in data/sources/cosmopedia \
		--out data/wiki-650M --tokens $(XL_MIX_TOKENS) \
		--tokenizer data/wiki-650M/tokenizer.json

data:
	@case "$(DATA_SIZE)" in \
		medium) $(MAKE) data-medium ;; \
		large) $(MAKE) data-large ;; \
		*) echo "data size must be 'medium' or 'large' (the 100M corpus is the frozen data/wiki-100M build; massive reuses large)"; exit 1 ;; \
	esac

# data/wiki-200M is the corpus the medium model trains on; refuse while a run is active.
data-medium:
	@if pgrep -f '[w]ikilm-train --config' >/dev/null; then \
		echo "refusing: training is running; data/wiki-200M is in use"; exit 1; fi
	$(MAKE) fetch tokenize prepare

# data/wiki-650M is separate from data/wiki-200M and safe to build alongside training.
data-large: check-medium-tokenizer fetch fetch-fineweb-xl fetch-math fetch-code \
	fetch-unix fetch-wikisource fetch-cosmopedia prepare-wiki prepare-fineweb \
	prepare-fineweb-xl prepare-math prepare-code prepare-unix prepare-wikisource \
	prepare-cosmopedia mix-large

train:
ifeq ($(size),large)
	@mem=$$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1); \
	if [ "$${mem:-0}" -lt 14000 ]; then \
		echo "large (650M) needs >= 14 GB free VRAM (found $${mem:-0} MB)"; \
		exit 1; \
	fi
endif
ifeq ($(size),massive)
	@mem=$$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1); \
	if [ "$${mem:-0}" -lt 40000 ]; then \
		echo "massive (1.5B) needs >= 40 GB free VRAM (found $${mem:-0} MB)"; \
		exit 1; \
	fi
endif
	$(UV) run wikilm-train --config $(TRAIN_CONFIG) $(TRAIN_ARGS)

sample:
	$(UV) run wikilm-sample --ckpt $(SAMPLE_CKPT) \
		--tokenizer $(TOKENIZER) --prompt "The history of"

sft:
	$(UV) run wikilm-sft --config $(SFT_CONFIG)

chat:
	$(UV) run wikilm-chat --ckpt $(CHAT_CKPT) --tokenizer $(CHAT_TOKENIZER)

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
		wikilm:local uv run wikilm-train --config $(TRAIN_CONFIG) $(TRAIN_ARGS)

# Remove generated data, checkpoints, and caches. Keeps the local toolchain
# (.tools/.python/.uv-cache/.venv) so `make setup` is not required afterwards.
# Refuses while a wiki-LM process is running.
#   make clean                     -> everything (data + checkpoints + caches)
#   make clean style=intermediates -> only intermediates: step-* archives, obsolete
#     model copies, data sources/bins, SFT data, caches. Keeps every final model
#     (checkpoints/*/last.pt for pretrain + SFT), their log.csv, and each corpus's
#     tokenizer.json + meta.json. Data must be rebuilt before training again.
clean:
	@if pgrep -f '[w]ikilm-(train|fetch|prepare|mix|tokenize|sft|chat|sample)' >/dev/null; then \
		echo "refusing to clean: a wiki-LM data/training process is running"; exit 1; fi
ifeq ($(style),intermediates)
	@echo "removing step-* archives, obsolete model copies, data sources/bins, SFT data, caches"
	@echo "keeping checkpoints/*/last.pt + log.csv and data/wiki-*/{tokenizer.json,meta.json}"
	rm -f checkpoints/*/step-*.pt
	@if [ -d checkpoints ]; then \
		for d in checkpoints/*/; do \
			case "$$(basename "$$d")" in \
				wiki-100M|wiki-100M-sft|wiki-200M|wiki-200M-sft|wiki-650M|wiki-650M-sft|wiki-1.5B|wiki-1.5B-sft) ;; \
				*) rm -rf "$$d" ;; \
			esac; \
		done; \
	fi
	rm -rf data/sources data/sft .cache .pytest_cache .ruff_cache .mypy_cache
	rm -f data/wiki-*/train.bin data/wiki-*/val.bin
	find src tests scripts -type d -name __pycache__ -prune -exec rm -rf {} +
	find src tests scripts -name '*.pyc' -delete
	@echo "clean done (intermediates; rebuild data before training)"
else
	@echo "removing data/, checkpoints/, and caches (local toolchain kept)"
	rm -rf data checkpoints .cache .pytest_cache .ruff_cache .mypy_cache
	find src tests scripts -type d -name __pycache__ -prune -exec rm -rf {} +
	find src tests scripts -name '*.pyc' -delete
	@echo "clean done"
endif
