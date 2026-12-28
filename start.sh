#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export APP_DIR="${APP_DIR:-$SCRIPT_DIR}"
[[ -f "$APP_DIR/sash/server.py" ]] || { echo "Missing sash/server.py in $APP_DIR" >&2; exit 1; }
export APP_DIR="$(cd -- "$APP_DIR" && pwd)"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    cat <<'EOF'
Usage: MODEL_PATH=/path/to/checkpoint bash start.sh [server arguments]
       bash start-auto.sh [quest|analysis|balanced|instant|compact] [--dry-run|--smoke|--bench]
       bash start.sh --smoke    # GPU checks only
       bash start.sh --bench    # action-only context benchmark, no HTTP server
After install.sh (or install_rocm.sh), the saved model path and GPU toolkit settings are loaded automatically.
Defaults: paged split-KV FP8 attention, ViT/decode CUDA graphs, reasoning on, 128K, rebalanced draft4096.
Uses .venv/bin/python if installed; override with PYTHON_BIN or VENV_DIR.
Alternative download: MODEL_REPO=owner/repo [MODEL_REVISION=sha] [MODEL_CHECKPOINT=subdir].
Install: pip install --no-build-isolation -e .  |  Verify: python -m sash.check_install --smoke
Environment settings override the defaults in sash/config.py (docs/CONFIGURATION.md).
Sampling flags override the corresponding environment settings:
  --reasoning-temperature FLOAT  Thought temperature (default here 0.7; >0).
  --reasoning-top-p FLOAT        Thought top-p (default here 0.9; 0<p<=1).
  --action-temperature FLOAT     Action temperature (default here 0.6; >0).
  --action-top-p FLOAT           Action top-p (default here 0.9; 0<p<=1).
  This launcher defaults to steadier sampling than sash/config.py (fewer stray
  clicks). Set ACTION_TEMPERATURE=1.0 ACTION_TOP_P=0.99 etc. to restore.
Modes:
  --reasoning     (default) keep up to --reasoning-history-rounds thought rounds
                  (default 15) as a protected prefix with a clean GDN checkpoint;
                  --force-thinking-steps (default 120; <=0 disables) forces a
                  thought after N-1 action turns, clearing all action frames
                  (sawtooth); action frames beyond --action-window-frames
                  (default 120) slide when forced thinking is disabled or larger.
  --no-reasoning  every reply is action-only; keep the newest --action-window-frames
                  frames (default 135).
EOF
    exit 0
fi
# Cloud runs supply an external directory. Standalone launchers keep their own defaults.
DATA_DIR="${LUMINE_DATA_DIR:-$APP_DIR}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$DATA_DIR/.install-cache/xdg}"
export HF_HOME="${HF_HOME:-$DATA_DIR/.install-cache/huggingface}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$DATA_DIR/.install-cache/torch-extensions}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$DATA_DIR/.install-cache/triton}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$DATA_DIR/.install-cache/cuda}"
export TMPDIR="${TMPDIR:-$DATA_DIR/.install-cache/tmp}"
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$TMPDIR"
if [[ -f "$DATA_DIR/.install-cache/launch.env" ]]; then
    source "$DATA_DIR/.install-cache/launch.env"
    if [[ -z "${MODEL_PATH:-}" && -z "${MODEL_REPO:-}" ]]; then
        export MODEL_PATH="${LUMINE_MODEL_PATH:-}"
    fi
    export CUDA_HOME="${CUDA_HOME:-${LUMINE_CUDA_HOME:-}}"
    if [[ -n "$CUDA_HOME" ]]; then
        export PATH="$CUDA_HOME/bin:$PATH"
        export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
    if [[ -n "${LUMINE_VENV_DIR:-}" && -z "${VENV_DIR:-}" ]]; then
        export VENV_DIR="$LUMINE_VENV_DIR"
    fi
    if [[ -n "${LUMINE_ROCM_PATH:-}" ]]; then
        export ROCM_PATH="${ROCM_PATH:-$LUMINE_ROCM_PATH}"
        if [[ -e /dev/dxg ]]; then
            # Strip WSL2 Windows drive mounts (/mnt/c, etc.) so ROCm/Triton use Linux toolchains.
            _rocm_cleaned_path=$(printf '%s' "$PATH" | tr ':' '\n' | { grep -Ev '^/mnt/[a-zA-Z](/|$)' || true; } | paste -sd:)
            export PATH="$ROCM_PATH/bin${_rocm_cleaned_path:+:$_rocm_cleaned_path}"
        else
            export PATH="$ROCM_PATH/bin:$PATH"
        fi
        export LD_LIBRARY_PATH="$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
    if [[ -n "${LUMINE_HSA_ENABLE_DXG_DETECTION:-}" ]]; then
        export HSA_ENABLE_DXG_DETECTION="${HSA_ENABLE_DXG_DETECTION:-$LUMINE_HSA_ENABLE_DXG_DETECTION}"
    fi
    if [[ -n "${LUMINE_HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
        export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-$LUMINE_HSA_OVERRIDE_GFX_VERSION}"
    fi
    if [[ -n "${LUMINE_ROCPROFILER_REGISTER_ENABLED:-}" ]]; then
        export ROCPROFILER_REGISTER_ENABLED="${ROCPROFILER_REGISTER_ENABLED:-$LUMINE_ROCPROFILER_REGISTER_ENABLED}"
    fi
    if [[ -n "${LUMINE_TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-}" ]]; then
        export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL="${TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-$LUMINE_TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL}"
    fi
    if [[ -n "${LUMINE_CC:-}" ]]; then
        export CC="${CC:-$LUMINE_CC}"
    fi
fi
# Steadier sampling for live game control: low-probability stray clicks and
# cursor jitter are cut. Environment (incl. launch.env) and --*-temperature /
# --*-top-p flags still override these.
export ACTION_TEMPERATURE="${ACTION_TEMPERATURE:-0.6}"
export ACTION_TOP_P="${ACTION_TOP_P:-0.9}"
export REASONING_TEMPERATURE="${REASONING_TEMPERATURE:-0.7}"
export REASONING_TOP_P="${REASONING_TOP_P:-0.9}"
if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -x "${VENV_DIR:-$DATA_DIR/.venv}/bin/python" ]]; then
        PYTHON_BIN="${VENV_DIR:-$DATA_DIR/.venv}/bin/python"
    else
        PYTHON_BIN=python3
    fi
fi
if [[ "$PYTHON_BIN" == */* ]]; then
    PYTHON_BIN="$(cd -- "$(dirname -- "$PYTHON_BIN")" && pwd)/$(basename -- "$PYTHON_BIN")"
fi
export PYTHONPATH="$APP_DIR${PYTHONPATH:+:$PYTHONPATH}"
if [[ "$#" == 1 && "$1" == --hardware-plan ]]; then
    # Probe with the exact interpreter, CUDA libraries and device mask used for serving.
    cd "$DATA_DIR"
    exec "$PYTHON_BIN" -m sash.auto_tune
fi
if [[ "$#" == 1 && "$1" == --smoke ]]; then
    exec "$PYTHON_BIN" -m sash.check_install --smoke
fi
"$PYTHON_BIN" -m sash.check_install
if [[ -z "${MODEL_PATH:-}" ]]; then
    : "${MODEL_REPO:?Set MODEL_PATH or MODEL_REPO explicitly; the installer does not choose model weights}"
    MODEL_PATH=$("$PYTHON_BIN" - <<'PYMODEL'
import os
from pathlib import Path
from huggingface_hub import snapshot_download
subdir = os.environ.get('MODEL_CHECKPOINT', '').strip('/')
root = snapshot_download(os.environ['MODEL_REPO'], revision=os.environ.get('MODEL_REVISION'),
                         allow_patterns=[subdir + '/**'] if subdir else None)
print(Path(root) / subdir)
PYMODEL
)
    export MODEL_PATH
fi
[[ -f "$MODEL_PATH/config.json" ]] || { echo "No config.json in MODEL_PATH=$MODEL_PATH" >&2; exit 1; }
export MODEL_PATH="$(cd -- "$MODEL_PATH" && pwd)"
cd "$DATA_DIR"
if [[ "$#" == 1 && "$1" == --bench ]]; then
    if [[ "$DATA_DIR" == "$APP_DIR" ]]; then exec "$PYTHON_BIN" tests/bench_context.py --summary; fi
    exec "$PYTHON_BIN" "$APP_DIR/tests/bench_context.py" --summary
fi
if [[ -n "${LUMINE_DATA_DIR:-}" ]]; then cd "$DATA_DIR/logs"; fi
exec "$PYTHON_BIN" -m sash.server --host "${SERVER_HOST:-0.0.0.0}" --port "${PORT:-8000}" "$@"
