#!/usr/bin/env bash
# Control script for Qwen3.6-35B-A3B-4bit Bare-Metal Metal 4.1 + NAX Engine
# (MLX Q4 g64 + Q4_0 NAX DFlash2 + Auto-Scaling Bayes c1/c4 Pruner + GPU Prefix Pool).
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

HOST="${HOST:-${QWEN36_HOST:-0.0.0.0}}"
PORT="${PORT:-${QWEN36_PORT:-8115}}"
MAX_CTX="${MAX_CTX:-${QWEN36_MAX_CTX:-32768}}"
SLOTS="${SLOTS:-${QWEN36_SLOTS:-0}}"
MODEL_NAME="${MODEL_NAME:-${QWEN36_MODEL_NAME:-qwen3.6-35b-a3b}}"
detect_dir() {
  for p in "$@"; do
    if [[ -n "$p" && -d "$p" ]]; then echo "$p"; return 0; fi
  done
  echo "$1"
}

if [[ -n "${MODEL_DIR:-}" ]]; then
  MODEL_DIR="$MODEL_DIR"
elif [[ -n "${QWEN36_MODEL_DIR:-}" ]]; then
  MODEL_DIR="$QWEN36_MODEL_DIR"
else
  MODEL_DIR="$(detect_dir     "$HOME/apps/ai/models/mlx-serve/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit"     "$HOME/apps/ai/models/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit"     "/Users/Shared/ai/models/mlx-serve/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit"     "$HOME/models/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit")"
fi

if [[ -n "${DRAFT_DIR:-}" ]]; then
  DFLASH_DIR="$DRAFT_DIR"
elif [[ -n "${QWEN36_DFLASH_DIR:-}" ]]; then
  DFLASH_DIR="$QWEN36_DFLASH_DIR"
else
  DFLASH_DIR="$(detect_dir     "$HOME/apps/ai/models/incoai/Qwen3.6-35B-A3B-DFlash2"     "/Users/Shared/ai/models/incoai/Qwen3.6-35B-A3B-DFlash2"     "$HOME/models/incoai/Qwen3.6-35B-A3B-DFlash2")"
  [[ -d "$DFLASH_DIR" ]] || DFLASH_DIR=""
fi

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_BIN="$PYTHON_BIN"
elif [[ -n "${QWEN36_PYTHON:-}" ]]; then
  PYTHON_BIN="$QWEN36_PYTHON"
elif [[ -x "${DIR}/.venv/bin/python" ]]; then
  PYTHON_BIN="${DIR}/.venv/bin/python"
else
  PYTHON_BIN="python3"
fi

usage() {
  cat <<EOF
Usage: $0 {start|run|stop|restart|status} [options]

Commands:
  start     Start the HTTP server in the background and wait for /health
  run       Run the HTTP server in the foreground
  stop      Stop the running HTTP server on PORT
  restart   Stop then start the HTTP server
  status    Check whether the HTTP server is responding on /health

Options:
  --host HOST             Bind host (default: $HOST)
  --port PORT             Bind port (default: $PORT)
  --model-dir PATH        Target model weights directory (default: $MODEL_DIR)
  --draft-dir PATH        DFlash2 drafter weights directory (alias: --dflash-dir)
  --max-ctx TOKENS        Maximum context length (default: $MAX_CTX)
  --slots N               Concurrent continuous-batching slots (default: auto 32 on >=96 GiB / 4 otherwise)
  --model-name NAME       Served OpenAI/Anthropic model ID (default: $MODEL_NAME)
  -h, --help              Show this help message

Environment variables:
  MODEL_DIR / QWEN36_MODEL_DIR, DRAFT_DIR / QWEN36_DFLASH_DIR, HOST / QWEN36_HOST,
  PORT / QWEN36_PORT, MAX_CTX / QWEN36_MAX_CTX, MODEL_NAME / QWEN36_MODEL_NAME,
  QWEN36_DFLASH_TAU, QWEN36_DF_PRUNE_V, QWEN36_BAYES_PRUNE, QWEN36_C4_BAYES,
  QWEN36_C4_VERIFY_B, QWEN36_MAX_TREE_BR, QWEN36_SK_VAL, QWEN36_Q4_SK, QWEN36_DISABLE_DFLASH
EOF
}

CMD=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    start|run|stop|restart|status)
      CMD="$1"; shift ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --draft-dir|--dflash-dir) DFLASH_DIR="$2"; shift 2 ;;
    --max-ctx) MAX_CTX="$2"; shift 2 ;;
    --slots) SLOTS="$2"; shift 2 ;;
    --model-name) MODEL_NAME="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$CMD" ]] || { usage >&2; exit 2; }

LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/server-${PORT}.log"
PID_FILE="$LOG_DIR/server-${PORT}.pid"
URL="http://127.0.0.1:${PORT}"

# Tuned defaults (Move 37 R3 winner: Q4_0 NAX DFlash2 + Auto-Scaling Bayes c1 & c4 Pruner + GPU Prefix Pool;
# Apple Ultra auto-selects bp=2 + SK=8)
if sysctl -n machdep.cpu.brand_string 2>/dev/null | grep -q "Ultra"; then
  DEFAULT_BP=2
else
  DEFAULT_BP=1
fi
export QWEN36_DFLASH_TAU="${QWEN36_DFLASH_TAU:-0.60}"
export QWEN36_DF_PRUNE_V="${QWEN36_DF_PRUNE_V:-100000}"
export QWEN36_DRAFT_V="${QWEN36_DRAFT_V:-65536}"
export QWEN36_BAYES_PRUNE="${QWEN36_BAYES_PRUNE:-${DEFAULT_BP}}"
export QWEN36_C4_BAYES="${QWEN36_C4_BAYES:-1}"
export QWEN36_HETERO_BATCH="${QWEN36_HETERO_BATCH:-1}"
export QWEN36_MAX_TREE_BR="${QWEN36_MAX_TREE_BR:-0}"
export QWEN36_NGRAM="${QWEN36_NGRAM:-1}"
export QWEN36_TOPK_MODE="${QWEN36_TOPK_MODE:-0}"
export QWEN36_C4_MTP_K="${QWEN36_C4_MTP_K:-0}"
export QWEN36_C4_VERIFY_B="${QWEN36_C4_VERIFY_B:-8}"

ensure_built() {
  if [[ ! -x "$DIR/build/qwen36-http" ]]; then
    echo "Building qwen36-http..."
    make -j4 build/qwen36-http
  fi
}

url_ready() { curl -sf -m 3 "${URL}/health" >/dev/null 2>&1; }

cmd_start() {
  if url_ready; then echo "qwen36-35b-metal already running at ${URL}"; return 0; fi
  ensure_built
  nohup caffeinate -dims "$DIR/build/qwen36-http" \
    --host "$HOST" --port "$PORT" \
    --model-dir "$MODEL_DIR" \
    --dflash-dir "$DFLASH_DIR" \
    --max-ctx "$MAX_CTX" \
    --slots "$SLOTS" \
    --model-name "$MODEL_NAME" \
    --repo-dir "$DIR" \
    </dev/null >>"$LOG_FILE" 2>&1 &
  echo $! >"$PID_FILE"
  for _ in $(seq 1 160); do
    if url_ready; then echo "qwen36-35b-metal ready at ${URL}"; return 0; fi
    sleep 0.25
  done
  echo "ERROR: qwen36-35b-metal did not become ready on ${URL}" >&2
  tail -n 30 "$LOG_FILE" >&2 || true
  return 1
}

cmd_run() {
  ensure_built
  exec caffeinate -dims "$DIR/build/qwen36-http" \
    --host "$HOST" --port "$PORT" \
    --model-dir "$MODEL_DIR" \
    --dflash-dir "$DFLASH_DIR" \
    --max-ctx "$MAX_CTX" \
    --slots "$SLOTS" \
    --model-name "$MODEL_NAME" \
    --repo-dir "$DIR"
}

cmd_stop() {
  if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
  fi
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill "$lp" 2>/dev/null || true
  done
  for _ in $(seq 1 20); do
    lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1 || return 0
    sleep 0.25
  done
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill -9 "$lp" 2>/dev/null || true
  done
}

case "$CMD" in
  start) cmd_start ;;
  run) cmd_run ;;
  stop) cmd_stop ;;
  restart) cmd_stop; cmd_start ;;
  status) url_ready && echo "running at ${URL}" || { echo "stopped"; exit 1; } ;;
esac
