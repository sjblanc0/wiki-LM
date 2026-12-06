#!/usr/bin/env bash
# Wait for a training run to reach the target step, then notify.
# Usage: scripts/watch_training.sh [target_step] [log_csv]
# Env: WIKILM_NOTIFY=0 disables desktop notifications; WIKILM_POLL=seconds.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
TARGET="${1:-45000}"
LOG="${2:-checkpoints/wiki-100M/log.csv}"

notify() {
  if [[ "${WIKILM_NOTIFY:-1}" == "1" ]] && command -v notify-send >/dev/null 2>&1; then
    notify-send -u "${2:-normal}" "wiki-LM" "$1" || true
  fi
}

while true; do
  step=0
  if [[ -f "$LOG" ]]; then
    step=$(tail -n 1 "$LOG" | cut -d, -f1)
    step=${step:-0}
  fi
  if (( step >= TARGET - 1 )); then
    echo "training reached step $step (target $TARGET) in $LOG"
    notify "Training finished at step $step" normal
    exit 0
  fi
  if ! pgrep -f '[w]ikilm-train --config' >/dev/null 2>&1; then
    echo "training process exited at step $step (target $TARGET not reached)"
    notify "Training stopped at step $step" critical
    exit 1
  fi
  sleep "${WIKILM_POLL:-300}"
done
