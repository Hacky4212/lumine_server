#!/usr/bin/env bash
# Single-GPU cloud presets. Keep the normal installer, caches and startup checks.
set -euo pipefail

target=${1:-}
case "$target" in
    auto|32g|4090) shift ;;
    *) echo 'Usage: bash start-cloud.sh {auto|4090|32g} [preset] [--dry-run|--smoke|--bench]' >&2; exit 2 ;;
esac

usage() {
    cat <<EOF
Usage: bash start-$target.sh [quest|analysis|balanced|instant|compact] [--dry-run|--smoke|--bench]
  quest     128K, reasoning after at most 25 turns without a thought (default)
  analysis  128K, request a thought on every turn for detailed evaluation
  balanced  128K, original 120-turn reasoning schedule
  instant   128K, action-only with 64 recent frames
  compact    64K, shorter context for memory pressure
Use PORT and SERVER_HOST to change the default 127.0.0.1:8000.
Set MODEL_PATH and PYTHON_BIN as for start.sh, or reuse the installed settings.
Auto mode caps context and history by free VRAM and sizes CPU pools at startup.
--dry-run prints the plan without loading weights. Auto mode queries the CUDA device.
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
        quest|analysis|balanced|instant|compact)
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
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export MAX_LEN=131072 KV_CACHE_DTYPE=fp8 TP_SIZE=1 PINNED_EMBED_OFFLOAD=0
export SKIP_ENGINE_WARMUP=0 ASYNC_CONTEXT_COMPACT=1
sm=
if [[ "$target" == auto ]]; then
    plan=$(bash "$script_dir/start.sh" --hardware-plan)
    plan_pattern='^(89|90|120) (0|32768|65536|131072) [1-8] [1-4]$'
    if [[ ! "$plan" =~ $plan_pattern ]]; then
        echo 'Invalid hardware plan. Check the selected Python environment.' >&2
        exit 1
    fi
    read -r sm limit threads jobs <<< "$plan"
    if [[ "$limit" == 0 ]]; then
        echo 'Auto mode found <14 GiB free. Check nvidia-smi and CUDA_VISIBLE_DEVICES before loading weights.' >&2
        if [[ "$mode" != --smoke ]]; then exit 1; fi
        limit=32768
    fi
    export MAX_LEN="$limit" OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
    export MAX_JOBS="${MAX_JOBS:-$jobs}" VISION_FEATURE_CACHE=0
    # Re-evaluate hardware defaults if this shell was used for a different GPU.
    unset UNIFIED_DECODE_GRAPH FUSED_FP8_DECODE VIT_FP8_OPT FUSED_DECODE_NSPLIT SM90_FP8_NSPLIT SM90_FA3_KV
    if [[ "$sm" != 90 && "${ATTENTION_BACKEND:-}" == fa3 ]]; then unset ATTENTION_BACKEND; fi
    printf 'device=sm%s OMP_NUM_THREADS=%s MAX_JOBS=%s\n' "$sm" "$OMP_NUM_THREADS" "$MAX_JOBS"
fi
if [[ "$target" == 4090 || "$sm" == 89 ]]; then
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
    analysis) interval=1 ;;
    balanced) interval=120 ;;
    instant) frames=64 ;;
    compact) if (( MAX_LEN > 65536 )); then MAX_LEN=65536; fi ;;
esac
case "$MAX_LEN" in
    65536) frames=48; history=8 ;;
    32768) frames=22; history=6 ;;
esac
args=(--idle-reset-secs 3600 --action-window-frames "$frames" --run-note "cloud-$target-$preset")
if [[ "$preset" == instant ]]; then
    args+=(--no-reasoning)
else
    args+=(--reasoning --reasoning-history-rounds "$history" --force-thinking-steps "$interval")
fi
printf 'target=%s preset=%s mode=%s MAX_LEN=%s KV_CACHE_DTYPE=%s TP_SIZE=%s\n' \
    "$target" "$preset" "$mode" "$MAX_LEN" "$KV_CACHE_DTYPE" "$TP_SIZE"
if [[ "$target" == 4090 || "$sm" == 89 ]]; then
    printf 'SM89 FUSED_DECODE_NSPLIT=%s VISION_FEATURE_CACHE=%s ATTENTION_BACKEND=%s\n' \
        "$FUSED_DECODE_NSPLIT" "$VISION_FEATURE_CACHE" "${ATTENTION_BACKEND:-auto}"
fi
if [[ "$mode" == serve || "$mode" == --dry-run ]]; then
    printf 'host=%s port=%s server flags: %s\n' "$SERVER_HOST" "$PORT" "${args[*]}"
else
    args=("$mode")
fi
if [[ "$mode" == --dry-run ]]; then exit 0; fi

if [[ "$target" != auto ]] && command -v nvidia-smi >/dev/null 2>&1; then
    echo 'Device inventory (all GPUs visible to nvidia-smi):'
    nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv || \
        echo 'GPU memory query failed; continuing with the normal startup checks.' >&2
fi
exec bash "$script_dir/start.sh" "${args[@]}"
