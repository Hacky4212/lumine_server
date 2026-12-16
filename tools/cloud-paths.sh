# Shared by the cloud deploy and run commands. Resolving paths must not create files.
LUMINE_APP_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
LUMINE_DATA_DIR=$(realpath -m -- "${LUMINE_DATA_DIR:-$LUMINE_APP_DIR-data}")
export LUMINE_APP_DIR LUMINE_DATA_DIR
require_external() {
    local resolved
    resolved=$(realpath -m -- "$1") || exit 1
    if [[ "$resolved" == / || "$resolved" == "$LUMINE_APP_DIR" || "$resolved" == "$LUMINE_APP_DIR/"* ]]; then
        printf 'Use a data or model directory outside the Server checkout: %s\n' "$resolved" >&2
        exit 1
    fi
}
require_external "$LUMINE_DATA_DIR"
cache="$LUMINE_DATA_DIR/.install-cache"
for path in "$cache" "$LUMINE_DATA_DIR"/{.venv,logs,logs/server.jsonl,models} \
            "$cache"/{tmp,package,python,bootstrap,pycache,xdg,huggingface,modelscope,torch-extensions,triton,cuda,pip,uv-cache}; do
    require_external "$path"
done
unset PYTHONPATH PYTHONHOME PIP_TARGET PIP_USER PIP_PREFIX VIRTUAL_ENV
export PYTHONNOUSERSITE=1 PYTHONPYCACHEPREFIX="$cache/pycache" GIT_OPTIONAL_LOCKS=0
export PIP_CACHE_DIR="$cache/pip" PIP_DISABLE_PIP_VERSION_CHECK=1
export XDG_CACHE_HOME="$cache/xdg" HF_HOME="$cache/huggingface" TMPDIR="$cache/tmp"
export MODELSCOPE_CACHE="$cache/modelscope" HF_HUB_CACHE="$HF_HOME/hub" HF_XET_CACHE="$HF_HOME/xet"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export TORCH_EXTENSIONS_DIR="$cache/torch-extensions" TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda"
export UV_CACHE_DIR="$cache/uv-cache" UV_PYTHON_INSTALL_DIR="$cache/python"
