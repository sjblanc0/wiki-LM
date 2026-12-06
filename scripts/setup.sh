#!/usr/bin/env bash
# Install everything inside this directory: uv binary, Python, cache, venv.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export UV_INSTALL_DIR="$ROOT/.tools"
export UV_PYTHON_INSTALL_DIR="$ROOT/.python"
export UV_CACHE_DIR="$ROOT/.uv-cache"
export UV_NO_MODIFY_PATH=1
export HF_HOME="$ROOT/.cache/hf"

mkdir -p "$UV_INSTALL_DIR" "$UV_PYTHON_INSTALL_DIR" "$UV_CACHE_DIR" "$HF_HOME"

if [[ ! -x "$UV_INSTALL_DIR/uv" ]]; then
  echo "==> installing uv into .tools/"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

"$UV_INSTALL_DIR/uv" --version
echo "==> installing python 3.12 into .python/"
"$UV_INSTALL_DIR/uv" python install 3.12

if [[ -f uv.lock ]]; then
  echo "==> syncing from uv.lock (frozen)"
  "$UV_INSTALL_DIR/uv" sync --frozen
else
  echo "==> no uv.lock yet: resolving and writing one"
  "$UV_INSTALL_DIR/uv" lock
  "$UV_INSTALL_DIR/uv" sync --frozen
fi

echo
echo "==> done. local env:"
du -sh .tools .python .uv-cache .venv 2>/dev/null || true
