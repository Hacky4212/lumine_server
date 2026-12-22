#!/usr/bin/env bash
# Separate from deployment and serving. Use the existing environment and model.
set -Eeuo pipefail
umask 077
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    cat <<'EOF'
bash finetune.sh --dataset DIR --check
bash finetune.sh --dataset DIR --output NEW_DIR [--base DIR] [--adapter-only | --compare-only CANDIDATE]
                  [--rank 8] [--alpha 16] [--lr 0.0001] [--epochs 1] [--accumulate 4] [--seed 42]
                  [--max-steps 0] [--max-length 4096] [--max-new-tokens 128] [--device cuda|cpu]
                  [--context-steps 0]
默认读取最近一次部署的模型。仅进行离线操作，完成后不切换服务。详见 docs/FINETUNE.zh-CN.md。
EOF
    exit 0
fi

fail() { printf 'Offline training stopped: %s\n' "$*" >&2; exit 1; }
. "$(dirname -- "${BASH_SOURCE[0]}")/tools/cloud-paths.sh"
exec 9< "$LUMINE_APP_DIR"
flock -n 9 || fail 'Stop deployment, serving or the other training run first.'
py="$LUMINE_DATA_DIR/.venv/bin/python"
[[ -x "$py" && -s "$cache/launch.env" ]] || fail 'Run bash deploy.sh first.'
unset LUMINE_MODEL_PATH LUMINE_CUDA_HOME
. "$cache/launch.env"
require_external "${LUMINE_MODEL_PATH:-/}"
export CUDA_HOME="$LUMINE_CUDA_HOME" CUDA_PATH="$LUMINE_CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec "$py" -B "$LUMINE_APP_DIR/tools/finetune.py" --base "$LUMINE_MODEL_PATH" "$@"
