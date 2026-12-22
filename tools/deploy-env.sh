#!/usr/bin/env bash
# Called by deploy.sh with a directory lock, using the operator's current checkout.
set -Eeuo pipefail
umask 077
. "$(dirname -- "$0")/cloud-paths.sh"
cd "$LUMINE_DATA_DIR"
model=$1
provider=$2
repair=$3
py="$PWD/.venv/bin/python"
helper="$cache/bootstrap/bin/python"
die() { printf 'Deployment stopped: %s\n' "$*" >&2; exit 1; }

unset MODEL_PATH MODEL_REPO LUMINE_MODEL_PATH LUMINE_CUDA_HOME
export PYTHONPATH="$LUMINE_APP_DIR" PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-90}"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"
if [[ -f "$cache/launch.env" ]]; then . "$cache/launch.env"; fi
if [[ -f "$cache/cuda.env" ]]; then . "$cache/cuda.env"; fi
model=$(realpath -m -- "${model:-${LUMINE_MODEL_PATH:-$PWD/models/Lumine2}}")
require_external "$model"
require_external "$model/.lumine-download"
[[ "$model" != "$PWD" ]] || die 'Choose a separate model directory.'
model_tool="$LUMINE_APP_DIR/tools/prepare_model.py"
keep_release=0
if [[ "$model" == "${LUMINE_MODEL_PATH:-}" && -n "${LUMINE_APPROVED_VERSION:-}" ]]; then
    keep_release=1
elif [[ "$model" != "${LUMINE_MODEL_PATH:-}" && ( -e "$model/merge.json" ||
        ( "${model##*/}" == candidate && -e "$model/../plan.json" ) ) ]]; then
    die 'Candidate models need explicit approval. Use bash run.sh --candidate TRAINING_OUTPUT quest for a trial.'
fi
if [[ "$provider" == local ]]; then
    /usr/bin/python3 "$model_tool" --check --model-dir "$model" || die 'Local checkpoint is incomplete. Check --model-dir.'
fi

printf '\n[3/4] Python, CUDA and GPU kernel checks\n'
bootstrap() {
    if ! "$helper" -m pip --version >/dev/null 2>&1; then
        /usr/bin/python3 -m venv "$cache/bootstrap"
    fi
    export PATH="$cache/bootstrap/bin:$PATH"
}
use_cuda() {
    export CUDA_HOME="$LUMINE_CUDA_HOME" CUDA_PATH="$LUMINE_CUDA_HOME"
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}
# pip check covers transitive constraints. Compare the current project requirements
# too, since the editable installation may still have the previous commit's metadata.
check_requirements() {
    "$py" -m pip check || return 1
    "$py" - <<'PY'
import os, sys, tomllib
from importlib.metadata import version, PackageNotFoundError
from packaging.requirements import Requirement
with open(os.path.join(os.environ["LUMINE_APP_DIR"], "pyproject.toml"), "rb") as src:
    project = tomllib.load(src)["project"]
missing = []
for line in [*project["dependencies"], "ninja", "setuptools>=77,<82", "wheel"]:
    req = Requirement(line)
    if req.marker is not None and not req.marker.evaluate():
        continue
    try:
        current = version(req.name)
        if req.name in ("torch", "torchvision") and not current.endswith("+cu130"):
            missing.append(f"{req.name} CUDA 13.0 build")
        if req.name == "nvidia-cutlass-dsl" and "cu13" in req.extras:
            if version("nvidia-cutlass-dsl-libs-cu13") != current:
                missing.append("matching CUTLASS CUDA 13 libraries")
        if current in req.specifier:
            continue
    except PackageNotFoundError:
        pass
    missing.append(str(req))
if missing:
    sys.exit(f"Needs installation: {', '.join(missing)}")
PY
}
python_ready() {
    [[ -x "$py" ]] && "$py" -c 'import sys, pip; sys.exit(sys.version_info[:2] != (3, 13))'
}
reusable() (
    [[ -n "${LUMINE_CUDA_HOME:-}" && -x "$LUMINE_CUDA_HOME/bin/nvcc" ]] || exit 1
    use_cuda
    nvcc --version | grep -Eq 'release 13\.(0|3),' || exit 1
    python_ready && check_requirements && "$py" -m sash.check_install --smoke
)
if (( !repair )) && reusable; then
    action=reused
    echo 'Verified existing Python and CUDA installation.'
else
    action=installed
    if [[ -e .venv || -L .venv ]] && ! python_ready; then
        [[ ! -L .venv && -f .venv/pyvenv.cfg ]] || die 'Unrecognized .venv. Move it aside and retry.'
        backup=$(mktemp -d "$cache/previous-venv.XXXXXXXX")
        mv -- .venv "$backup/.venv"
        echo "Preserved unusable virtual environment in $backup/.venv"
    fi
    if [[ ! -x "$py" ]] && ! python3.13 -c 'import venv,ensurepip' 2>/dev/null &&
            ! command -v uv >/dev/null && [[ ! -x "$cache/uv/uv" ]]; then
        bootstrap
        if ! command -v uv >/dev/null; then "$helper" -m pip install uv; fi
    fi
    bash "$LUMINE_APP_DIR/install.sh" --prepare-env
    . "$cache/cuda.env"
    check_requirements
fi
use_cuda
printf '\n[4/4] Model and tokenizer: %s\n' "$model"
# Check after repairing the Python environment. Never repair an approved
# checkpoint with unrelated base weights, or discard its rollback point.
if (( keep_release )); then
    check_release --base "$model" --approved "$LUMINE_APPROVED_VERSION" || die 'Approved model changed.'
fi
if ! "$py" "$model_tool" --check --model-dir "$model" 2>/dev/null; then
    [[ "$provider" != local ]] || die 'Local model check failed.'
    mkdir -p -- "$model"
    df -h "$model"
    # Do not spend time downloading a full checkpoint to a volume too small for it.
    if [[ ! -d "$model/.lumine-download" ]] && ! compgen -G "$model/*.safetensors" >/dev/null; then
        free=$(df -B1 --output=avail "$model" | tail -n 1)
        (( free >= 19306208736 )) || die 'Model needs about 18 GiB plus cache space. Use --model-dir on a larger disk.'
    fi
    bootstrap
    available=0
    if [[ "$provider" != modelscope ]] && "$helper" -m pip install huggingface_hub==1.31.0; then available=1; fi
    if [[ "$provider" != hf ]] && "$helper" -m pip install modelscope==1.40.3; then available=1; fi
    (( available )) || die 'Cannot install download tools. Check PyPI access or provide a local model.'
    "$helper" "$model_tool" --source "$provider" --model-dir "$model"
fi
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$py" - "$model" <<'PY'
import sys
from transformers import AutoProcessor
from sash import special_tokens
processor = AutoProcessor.from_pretrained(sys.argv[1], local_files_only=True)
special_tokens.validate(processor.tokenizer)
PY

# Do not replace the last successful launch settings on a failed validation.
report=$(mktemp "$cache/deployment.txt.XXXXXXXX")
settings=$(mktemp "$cache/launch.env.XXXXXXXX")
trap 'rm -f -- "$settings" "$report"' EXIT
{
    printf 'Lumine2 Server  %s\n' "$(date -u +%FT%TZ)"
    printf 'Directory: %s\nModel: %s\nModel source option: %s\nEnvironment: %s\nCUDA: %s\n' \
        "$PWD" "$model" "$provider" "$action" "$CUDA_HOME"
    printf 'Server: %s\n' "$LUMINE_APP_DIR"
    if [[ -d "$LUMINE_APP_DIR/.git" ]]; then git -C "$LUMINE_APP_DIR" log -1 --format='Git: %H' || true; fi
    grep '^PRETTY_NAME=' /etc/os-release || true
    printf 'Visible CPUs: %s\n' "$(nproc)"
    grep '^MemTotal:' /proc/meminfo || true
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
    nvcc --version
    if command -v dpkg-query >/dev/null; then
        dpkg-query -W git curl ca-certificates tar gzip util-linux tmux build-essential gcc g++ make pkg-config \
            python3 python3-venv cuda-keyring cuda-toolkit-13-0 2>/dev/null || true
    fi
    echo '[Server packages]'
    "$py" -V
    "$py" -m pip list --format=freeze
    if [[ -x "$helper" ]]; then
        echo '[Download and bootstrap packages]'
        "$helper" -m pip list --format=freeze || true
    fi
    printf '\n[Installation reference]\n'
    cat "$LUMINE_APP_DIR/docs/Server环境工具与安装命令.txt"
} > "$report"
printf 'LUMINE_MODEL_PATH=%q\nLUMINE_CUDA_HOME=%q\n' "$model" "$CUDA_HOME" > "$settings"
if (( keep_release )); then write_release_fields >> "$settings"; fi
mv -- "$report" "$cache/deployment.txt"
mv -- "$settings" "$cache/launch.env"
trap - EXIT
printf '\n部署完成，未启动服务。环境记录见 %s/deployment.txt\n' "$cache"
printf '需要运行时单独执行 cd %q && bash run.sh\n' "$LUMINE_APP_DIR"
