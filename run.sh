#!/usr/bin/env bash
# Runtime only. The same lock is held by deploy.sh during updates.
set -euo pipefail
umask 077
. "$(dirname -- "${BASH_SOURCE[0]}")/tools/cloud-paths.sh"
usage() { echo 'Usage: bash run.sh [quest|balanced|instant|compact]'; }
if (( $# > 1 )); then usage; exit 2; fi
case "${1:-quest}" in
    -h|--help) usage; exit 0 ;;
    quest|balanced|instant|compact) ;;
    *) usage; exit 2 ;;
esac
fail() { printf 'Cannot start: %s\n' "$*" >&2; exit 1; }
exec 9< "$LUMINE_APP_DIR"
flock -n 9 || fail 'Another deployment or server is active in this directory.'
[[ -x "$LUMINE_DATA_DIR/.venv/bin/python" && -s "$cache/launch.env" ]] || fail 'Run bash deploy.sh first.'
cd "$LUMINE_DATA_DIR"
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV MODEL_REPO MODEL_REVISION MODEL_CHECKPOINT LUMINE_MODEL_PATH LUMINE_CUDA_HOME
. .install-cache/launch.env
require_external "${LUMINE_MODEL_PATH:-/}"
[[ -d "${LUMINE_MODEL_PATH:-}" && -x "${LUMINE_CUDA_HOME:-}/bin/nvcc" ]] || fail 'Saved model or CUDA path missing. Run deployment again.'
export APP_DIR="$LUMINE_APP_DIR" PYTHON_BIN="$PWD/.venv/bin/python" VENV_DIR="$PWD/.venv" PYTHONNOUSERSITE=1
export CUDA_HOME="$LUMINE_CUDA_HOME" CUDA_PATH="$LUMINE_CUDA_HOME" MODEL_PATH="$LUMINE_MODEL_PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SERVER_HOST=127.0.0.1 PORT=8000
"$PYTHON_BIN" "$APP_DIR/tools/prepare_model.py" --check --model-dir "$MODEL_PATH" || fail 'Incomplete model. Run deployment again.'
mkdir -p logs
exec bash "$APP_DIR/start-auto.sh" "${1:-quest}"
