#!/usr/bin/env bash
# Single-GPU cloud presets. Keep the normal installer, caches and startup checks.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash start-32g.sh [quest|balanced|instant|compact] [--dry-run]
  quest     128K, reasoning after at most 25 turns without a thought (default)
  balanced  128K, original 120-turn reasoning schedule
  instant   128K, action-only with 64 recent frames
  compact    64K, shorter context for memory pressure
Use PORT and SERVER_HOST to change the default 127.0.0.1:8000.
Set MODEL_PATH and PYTHON_BIN as for start.sh, or reuse the installed settings.
--dry-run prints the effective preset without loading the model or touching the GPU.
EOF
}

preset=
preview=0
for arg in "$@"; do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
        --dry-run) preview=1 ;;
        quest|balanced|instant|compact)
            if [[ -n "$preset" ]]; then usage >&2; exit 2; fi
            preset=$arg ;;
        *) usage >&2; exit 2 ;;
    esac
done
preset=${preset:-quest}
export SERVER_HOST="${SERVER_HOST:-127.0.0.1}" PORT="${PORT:-8000}"
if [[ ! "$PORT" =~ ^[1-9][0-9]{0,4}$ ]] || (( PORT > 65535 )); then
    echo "PORT must be between 1 and 65535." >&2
    exit 2
fi

# Configure before start.sh imports the engine. Leave architecture selection to SASH.
export MAX_LEN=131072 KV_CACHE_DTYPE=fp8 TP_SIZE=1 PINNED_EMBED_OFFLOAD=0
export SKIP_ENGINE_WARMUP=0 ASYNC_CONTEXT_COMPACT=1
frames=120
history=15
interval=25
case "$preset" in
    balanced) interval=120 ;;
    instant) frames=64 ;;
    compact) export MAX_LEN=65536; frames=48; history=8 ;;
esac
args=(--idle-reset-secs 3600 --action-window-frames "$frames" --run-note "cloud-32g-$preset")
if [[ "$preset" == instant ]]; then
    args+=(--no-reasoning)
else
    args+=(--reasoning --reasoning-history-rounds "$history" --force-thinking-steps "$interval")
fi
printf 'preset=%s host=%s port=%s MAX_LEN=%s KV_CACHE_DTYPE=%s TP_SIZE=%s\n' \
    "$preset" "$SERVER_HOST" "$PORT" "$MAX_LEN" "$KV_CACHE_DTYPE" "$TP_SIZE"
printf 'server flags: %s\n' "${args[*]}"
if (( preview )); then exit 0; fi

if command -v nvidia-smi >/dev/null 2>&1; then
    echo 'Before loading weights (all GPUs visible to nvidia-smi):'
    nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv || \
        echo 'GPU memory query failed; continuing with the normal startup checks.' >&2
fi
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$script_dir/start.sh" "${args[@]}"
