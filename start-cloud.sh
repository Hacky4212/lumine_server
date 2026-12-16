#!/usr/bin/env bash
# Single-GPU cloud presets. Keep the normal installer, caches and startup checks.
set -euo pipefail

target=${1:-}
case "$target" in
    32g|4090) shift ;;
    *) echo 'Usage: bash start-cloud.sh {4090|32g} [preset] [--dry-run|--smoke|--bench]' >&2; exit 2 ;;
esac

usage() {
    cat <<EOF
Usage: bash start-$target.sh [quest|balanced|instant|compact] [--dry-run|--smoke|--bench]
  quest     128K, reasoning after at most 25 turns without a thought (default)
  balanced  128K, original 120-turn reasoning schedule
  instant   128K, action-only with 64 recent frames
  compact    64K, shorter context for memory pressure
Use PORT and SERVER_HOST to change the default 127.0.0.1:8000.
Set MODEL_PATH and PYTHON_BIN as for start.sh, or reuse the installed settings.
--dry-run prints the effective preset without loading the model or touching the GPU.
--smoke checks GPU kernels without loading model weights or starting HTTP.
--bench fills the selected KV capacity with a fixed action-only replay. Stop Server first.
EOF
}

preset=
mode=serve
for arg in "$@"; do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
        --dry-run|--smoke|--bench)
            if [[ "$mode" != serve ]]; then usage >&2; exit 2; fi
            mode=$arg ;;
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
if [[ "$target" == 4090 ]]; then
    # Keep Ada on the paged FP8 path even in a reused Hopper/Blackwell shell.
    # Let SASH select FA2 or portable for the remaining attention operations.
    if [[ "${ATTENTION_BACKEND:-}" == fa3 ]]; then unset ATTENTION_BACKEND; fi
    export FUSED_DECODE_NSPLIT=32 UNIFIED_DECODE_GRAPH=0 FUSED_FP8_DECODE=0 VIT_FP8_OPT=0
    # Changing screenshots should be predecoded on the CPU, not cached as exact duplicates.
    export VISION_FEATURE_CACHE=0
fi
if [[ "$mode" == --bench ]]; then export VISION_FEATURE_CACHE=0; fi
frames=120
history=15
interval=25
case "$preset" in
    balanced) interval=120 ;;
    instant) frames=64 ;;
    compact) export MAX_LEN=65536; frames=48; history=8 ;;
esac
args=(--idle-reset-secs 3600 --action-window-frames "$frames" --run-note "cloud-$target-$preset")
if [[ "$preset" == instant ]]; then
    args+=(--no-reasoning)
else
    args+=(--reasoning --reasoning-history-rounds "$history" --force-thinking-steps "$interval")
fi
printf 'target=%s preset=%s mode=%s MAX_LEN=%s KV_CACHE_DTYPE=%s TP_SIZE=%s\n' \
    "$target" "$preset" "$mode" "$MAX_LEN" "$KV_CACHE_DTYPE" "$TP_SIZE"
if [[ "$target" == 4090 ]]; then
    printf 'SM89 FUSED_DECODE_NSPLIT=%s VISION_FEATURE_CACHE=%s ATTENTION_BACKEND=%s\n' \
        "$FUSED_DECODE_NSPLIT" "$VISION_FEATURE_CACHE" "${ATTENTION_BACKEND:-auto}"
fi
if [[ "$mode" == serve || "$mode" == --dry-run ]]; then
    printf 'host=%s port=%s server flags: %s\n' "$SERVER_HOST" "$PORT" "${args[*]}"
else
    args=("$mode")
fi
if [[ "$mode" == --dry-run ]]; then exit 0; fi

if command -v nvidia-smi >/dev/null 2>&1; then
    echo 'Device inventory (all GPUs visible to nvidia-smi):'
    nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv || \
        echo 'GPU memory query failed; continuing with the normal startup checks.' >&2
fi
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$script_dir/start.sh" "${args[@]}"
