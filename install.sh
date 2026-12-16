#!/usr/bin/env bash
# 服务端安装：对应本仓库 README 的安装参考；在 Linux / WSL2 终端执行。
# Server installation: installation reference in this repository's README; run in a Linux / WSL2 terminal.
# 流程：检查 GPU 与编译工具 → 准备 CUDA → 安装 Python 与依赖 → 验证并保存。
# Steps: GPU and build tools → CUDA Toolkit → Python and dependencies → verify and save.
set -euo pipefail
APP_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DATA_DIR="${LUMINE_DATA_DIR:-$APP_DIR}"
CACHE_DIR="$DATA_DIR/.install-cache"
PACKAGE_DIR="$APP_DIR"
MODEL_DIR=${MODEL_PATH:-}
PREPARE_ENV=0
EXPLICIT_MODEL=0
usage() {
    cat <<'EOF'
Usage: bash install.sh [--prepare-env | --model-path /path/to/checkpoint]
用法：bash install.sh [--prepare-env | --model-path /模型目录]
--prepare-env verifies the GPU environment without model files and writes .install-cache/cuda.env only.
--prepare-env 只准备环境并检查 GPU，无需模型，只保存 .install-cache/cuda.env。
Installs build tools, CUDA 13.0 if needed, Python 3.13 and server dependencies.
自动安装编译工具、缺失的 CUDA 13.0、Python 3.13 和服务端依赖。
Automatic setup supports SM89, SM90 and SM120 on Ubuntu 22.04/24.04 x86_64 (including WSL2).
自动配置系统环境支持 Ubuntu 22.04/24.04 x86_64（含 WSL2）。
Other Linux distributions need build tools, curl, Git, pkg-config and CUDA 13.0/13.3 preinstalled.
其他 Linux 发行版需预装编译工具、curl、Git、pkg-config 和 CUDA 13.0/13.3。
Prompts for a local Lumine 2 checkpoint if no path was supplied or saved.
未指定或保存模型路径时，交互询问本地 Lumine 2 检查点目录。
After installation, use bash start-auto.sh for a cloud GPU with SSH forwarding.
安装完成后，在本仓库根目录运行 bash start-auto.sh 启动云端单卡服务。
EOF
}
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
while (($#)); do
    case "$1" in
        --model-path) (($# >= 2)) || fail '--model-path needs a directory'; MODEL_DIR=$2; EXPLICIT_MODEL=1; shift 2 ;;
        --prepare-env) PREPARE_ENV=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown option: $1 (use --help)" ;;
    esac
done
if ((PREPARE_ENV && EXPLICIT_MODEL)); then fail '--prepare-env and --model-path are mutually exclusive.'; fi
trap 'printf "Installation failed at line %s. Fix the error above and rerun install.sh.\n" "$LINENO" >&2' ERR
# 开始前：检查系统并确定模型路径；参数优先于上次保存的设置。
# Before installation: check the OS and resolve the model path; arguments override saved settings.
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || fail 'Run this script in Linux x86_64 / WSL2, not Windows PowerShell.'
cd "$APP_DIR"
if [[ -f "$CACHE_DIR/launch.env" ]]; then
    source "$CACHE_DIR/launch.env"
    MODEL_DIR=${MODEL_DIR:-${LUMINE_MODEL_PATH:-}}
fi
if ((PREPARE_ENV)); then
    unset MODEL_PATH MODEL_REPO
    if [[ -f "$CACHE_DIR/cuda.env" ]]; then source "$CACHE_DIR/cuda.env"; fi
else
    if [[ -z "$MODEL_DIR" ]]; then
        [[ -t 0 ]] || fail 'Supply --model-path /path/to/Lumine-2/checkpoint. Download weights from https://huggingface.co/LumineResearch/Lumine2 or https://huggingface.co/LumineResearch/Lumine2-EN.'
        read -r -p '模型目录 / Local Lumine 2 checkpoint directory (Linux path): ' MODEL_DIR
    fi
    [[ -f "$MODEL_DIR/config.json" ]] || fail "No config.json in '$MODEL_DIR'. Download the complete Lumine 2 checkpoint first."
    MODEL_DIR=$(cd -- "$MODEL_DIR" && pwd)
fi

# 云端部署将解释器和缓存放到 LUMINE_DATA_DIR。
# Cloud deployment supplies a separate data directory.
export UV_PYTHON_INSTALL_DIR="$CACHE_DIR/python"
export UV_CACHE_DIR="$CACHE_DIR/uv-cache"
export PIP_CACHE_DIR="$CACHE_DIR/pip"
export XDG_CACHE_HOME="$CACHE_DIR/xdg"
export TMPDIR="$CACHE_DIR/tmp"
export TORCH_EXTENSIONS_DIR="$CACHE_DIR/torch-extensions"
export TRITON_CACHE_DIR="$CACHE_DIR/triton"
export CUDA_CACHE_PATH="$CACHE_DIR/cuda"
mkdir -p "$TMPDIR" "$UV_PYTHON_INSTALL_DIR" "$UV_CACHE_DIR" "$PIP_CACHE_DIR" \
    "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"

# 1/4 · 检查 GPU 与编译工具 / Check GPU and build tools
# 先确认 NVIDIA GPU 可见；Ubuntu 自动安装编译工具，其他发行版检查已有工具。
# Confirm GPU access first; install build tools on Ubuntu, or check existing tools elsewhere.
printf '\n[1/4] 检查 GPU 与编译工具 / Checking GPU and build tools\n'
command -v nvidia-smi >/dev/null || fail 'NVIDIA GPU not visible. On WSL2 install/update the Windows NVIDIA driver first.'
nvidia-smi
require_supported_arch() {
    case "$1" in
        89|90|120) ;;
        *) fail "Automatic setup targets SM89 / SM90 / SM120; detected SM$1. See docs/INSTALL.md." ;;
    esac
}
# Reject an unambiguous single unsupported card before downloading PyTorch.
# CUDA_VISIBLE_DEVICES can remap multi-GPU machines, so PyTorch checks again below.
if cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits 2>/dev/null) &&
        [[ "$cap" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
    require_supported_arch "${BASH_REMATCH[1]}${BASH_REMATCH[2]}"
fi
ID= VERSION_ID=
[[ ! -f /etc/os-release ]] || source /etc/os-release
AUTO_UBUNTU=0
if [[ "$ID" == ubuntu && ( "$VERSION_ID" == 22.04 || "$VERSION_ID" == 24.04 ) ]]; then
    AUTO_UBUNTU=1
fi
as_root() {
    if ((EUID == 0)); then
        "$@"
    elif command -v sudo >/dev/null; then
        sudo "$@"
    else
        fail "Missing system dependencies require root or sudo. Ask the image owner to run: $*"
    fi
}
missing=()
if ! command -v gcc >/dev/null || ! command -v g++ >/dev/null || ! command -v make >/dev/null; then
    missing+=(build-essential)
fi
for tool in curl git pkg-config; do
    if ! command -v "$tool" >/dev/null; then missing+=("$tool"); fi
done
if ((AUTO_UBUNTU)) && [[ ! -s /etc/ssl/certs/ca-certificates.crt ]]; then
    missing+=(ca-certificates)
fi
if ((${#missing[@]})); then
    ((AUTO_UBUNTU)) || fail "Install missing build dependencies first: ${missing[*]}"
    printf 'Installing missing system dependencies: %s\n' "${missing[*]}"
    as_root apt-get update
    as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y "${missing[@]}"
fi

# 2/4 · 准备 CUDA Toolkit / Prepare CUDA Toolkit
# 优先使用指定或已有的 CUDA 13.0/13.3；缺失时在受支持的 Ubuntu 安装 13.0。
# Reuse a selected or existing CUDA 13.0/13.3; install 13.0 on supported Ubuntu if missing.
printf '\n[2/4] 准备 CUDA Toolkit / Preparing CUDA Toolkit\n'
compatible_cuda() {
    [[ -x "$1/bin/nvcc" ]] && "$1/bin/nvcc" --version 2>/dev/null | grep -Eq 'release 13\.(0|3),'
}
CUDA_ROOT=
candidates=("${CUDA_HOME:-}" "${LUMINE_CUDA_HOME:-}")
while IFS= read -r compiler; do
    if path=$(readlink -f "$compiler"); then candidates+=("${path%/bin/nvcc}"); fi
done < <(type -ap nvcc || true)
for candidate in "${candidates[@]}" /usr/local/cuda-13.0 /usr/local/cuda-13.3 /usr/local/cuda; do
    if [[ -n "$candidate" ]] && compatible_cuda "$candidate"; then
        CUDA_ROOT=$(cd -- "$candidate" && pwd)
        break
    fi
done
if [[ -n "${CUDA_HOME:-}" && "$CUDA_HOME" != "$CUDA_ROOT" ]]; then
    printf 'Ignoring stale or incompatible CUDA_HOME=%s\n' "$CUDA_HOME" >&2
fi
if [[ -z "$CUDA_ROOT" ]]; then
    ((AUTO_UBUNTU)) || fail 'Install CUDA Toolkit 13.0 or 13.3, then set CUDA_HOME and rerun.'
    if ! dpkg-query -W -f='${Status}' cuda-keyring 2>/dev/null | grep -q 'install ok installed'; then
        curl --fail --location --retry 3 \
            "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${VERSION_ID//./}/x86_64/cuda-keyring_1.1-1_all.deb" \
            -o "$CACHE_DIR/cuda-keyring.deb"
        as_root dpkg -i "$CACHE_DIR/cuda-keyring.deb"
    fi
    as_root apt-get update
    # 只安装 Toolkit：WSL2 使用 Windows 主机驱动，不安装 Linux GPU 驱动。
    # Toolkit only: WSL2 uses the Windows host driver, not a Linux GPU driver.
    as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y cuda-toolkit-13-0
    CUDA_ROOT=/usr/local/cuda-13.0
    compatible_cuda "$CUDA_ROOT" || fail "CUDA Toolkit 13.0 missing or incomplete at $CUDA_ROOT."
fi
printf 'CUDA Toolkit selected: %s\n' "$CUDA_ROOT"
export CUDA_HOME="$CUDA_ROOT"
export CUDA_PATH="$CUDA_ROOT"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 3/4 · 安装 Python 与服务端依赖 / Install Python and server dependencies
# 在 .venv 创建或复用 Linux Python 环境，与 Windows Client 环境分开。
# Create or reuse the Linux environment in .venv, separate from the Windows Client.
printf '\n[3/4] 安装 Python 与服务端依赖 / Installing Python and server dependencies\n'
# Do not let an activated download environment redirect imports or pip writes.
unset PYTHONHOME PYTHONPATH PIP_TARGET PIP_USER PIP_PREFIX VIRTUAL_ENV
export PYTHONNOUSERSITE=1
if [[ -n "${LUMINE_DATA_DIR:-}" ]]; then
    # Keep pip's editable build metadata and Python bytecode out of the checkout.
    . "$APP_DIR/tools/cloud-paths.sh"
    cd "$DATA_DIR"
    export PYTHONPATH="$APP_DIR"
    PACKAGE_DIR="$CACHE_DIR/package"
    mkdir -p -- "$PACKAGE_DIR"
    cp --remove-destination -- "$APP_DIR"/{pyproject.toml,README.md,LICENSE} "$PACKAGE_DIR/"
    if [[ -e "$PACKAGE_DIR/sash" && ! -L "$PACKAGE_DIR/sash" ]]; then
        fail "Expected a source link at $PACKAGE_DIR/sash"
    fi
    ln -sfnT -- "$APP_DIR/sash" "$PACKAGE_DIR/sash"
fi
if [[ ! -e "$DATA_DIR/.venv" ]] && command -v python3.13 >/dev/null &&
        python3.13 -c 'import ensurepip, venv' 2>/dev/null; then
    python3.13 -m venv "$DATA_DIR/.venv"
elif [[ ! -e "$DATA_DIR/.venv" ]]; then
    if command -v uv >/dev/null; then
        UV_BIN=$(command -v uv)
    elif [[ -x "$CACHE_DIR/uv/uv" ]]; then
        UV_BIN="$CACHE_DIR/uv/uv"
    else
        mkdir -p "$CACHE_DIR"
        curl --fail --location --retry 3 https://astral.sh/uv/install.sh -o "$CACHE_DIR/install-uv.sh"
        UV_INSTALL_DIR="$CACHE_DIR/uv" UV_NO_MODIFY_PATH=1 sh "$CACHE_DIR/install-uv.sh"
        UV_BIN="$CACHE_DIR/uv/uv"
    fi
    "$UV_BIN" venv --python 3.13 --seed "$DATA_DIR/.venv"
fi
PYTHON="$DATA_DIR/.venv/bin/python"
[[ -x "$PYTHON" ]] || fail '.venv is not a Linux environment. Move it aside and rerun.'
export VIRTUAL_ENV="$DATA_DIR/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 13), ".venv must use Python 3.13"'
# Set extension build parallelism before pip invokes CUDA compilers.
if [[ -z "${MAX_JOBS:-}" ]]; then
    MAX_JOBS=$("$PYTHON" -m sash.auto_tune --build-jobs)
    [[ "$MAX_JOBS" =~ ^[1-4]$ ]] || fail 'Invalid automatic build budget.'
    export MAX_JOBS
fi
printf 'CUDA build MAX_JOBS=%s\n' "$MAX_JOBS"
# 先安装 CUDA 版 PyTorch，再让项目 CUDA 扩展使用同一环境编译。
# Install CUDA-enabled PyTorch first, then compile project CUDA extensions against it.
"$PYTHON" -m pip install --upgrade pip 'setuptools>=77,<82' wheel packaging ninja
"$PYTHON" -m pip install torch==2.12.0+cu130 torchvision==0.27.0+cu130 --index-url https://download.pytorch.org/whl/cu130
GPU_ARCH=$("$PYTHON" -c 'import torch; m,n=torch.cuda.get_device_capability(); print(f"{m}{n}")')
require_supported_arch "$GPU_ARCH"
if [[ "$GPU_ARCH" != 90 && "${ATTENTION_BACKEND:-}" == fa3 ]]; then unset ATTENTION_BACKEND; fi
if ! "$PYTHON" -m pip install --no-build-isolation -e "$PACKAGE_DIR"; then
    # Both setup.py scripts may attempt a GitHub wheel download. Bypass only
    # those lookups on the retry and leave all pinned versions in effect.
    echo 'Retrying project install once with local CUDA extension builds.' >&2
    FLASH_ATTENTION_FORCE_BUILD=TRUE CAUSAL_CONV1D_FORCE_BUILD=TRUE \
        "$PYTHON" -m pip install --no-build-isolation --no-binary=flash-attn,causal-conv1d -e "$PACKAGE_DIR"
fi
if [[ "$GPU_ARCH" == 90 ]]; then
    # Only Hopper needs the extra FA3 build.
    "$PYTHON" -m pip install --no-build-isolation \
        'git+https://github.com/Dao-AILab/flash-attention.git@v2.8.3#subdirectory=hopper'
fi

# 4/4 · 验证并保存 / Verify and save
# GPU 检查通过后才保存模型与 CUDA 路径，供 start.sh 下次自动使用。
# Save model and CUDA paths only after GPU checks pass, for later start.sh runs.
printf '\n[4/4] 验证并保存 / Checking GPU kernels and saving startup settings\n'
"$PYTHON" -m sash.check_install --smoke
mkdir -p "$CACHE_DIR"
umask 077
settings="$CACHE_DIR/launch.env"
if ((PREPARE_ENV)); then settings="$CACHE_DIR/cuda.env"; fi
temporary=$(mktemp "$settings.XXXXXXXX")
trap 'rm -f -- "$temporary"' EXIT
{
    if ((!PREPARE_ENV)); then printf 'LUMINE_MODEL_PATH=%q\n' "$MODEL_DIR"; fi
    printf 'LUMINE_CUDA_HOME=%q\n' "$CUDA_HOME"
} > "$temporary"
mv -- "$temporary" "$settings"
trap - EXIT
if ((PREPARE_ENV)); then
    printf 'GPU environment verified. Saved %s\n' "$settings"
    exit 0
fi
printf '\n服务端安装完成 / Server installation complete. Model path saved for future launches.\n'
# 安装完成即退出；启动服务使用同目录下的 start.sh。
# Installation ends here; use start.sh in the same directory to run Server.
if [[ -f "$APP_DIR/start-auto.sh" ]]; then
    printf 'Single GPU with SSH forwarding: bash start-auto.sh quest\n'
else
    printf '下一步 / Next: bash start.sh --idle-reset-secs 3600 (from the repository root).\n'
fi
