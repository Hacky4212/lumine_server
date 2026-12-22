#!/usr/bin/env bash
# Deploy the current Server files. The operator manages Git separately.
set -Eeuo pipefail
umask 077
model=${MODEL_PATH:-}
source_name=auto
check=0
repair=0

usage() {
    cat <<'EOF'
bash deploy.sh [--model-dir DIR] [--source auto|hf|modelscope|local] [--check] [--repair]
按当前目录的代码部署或更新环境。不会拉取仓库，不启动或重启服务。
默认数据目录在项目旁边，名称为项目目录名加 -data。可用 LUMINE_DATA_DIR 指定外部路径。
--check       只检查现状，不安装
--repair      再次执行依赖安装和检查
--model-dir   指定仓库以外的模型目录
--source      auto 自动选择下载源，local 只使用已有模型
候选试跑使用 bash run.sh --candidate 训练输出目录 quest，会保留原启动配置。
需要运行时单独执行 bash run.sh
EOF
}
die() { printf 'Deployment stopped: %s\n' "$*" >&2; exit 1; }
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --check) check=1; shift ;;
        --repair) repair=1; shift ;;
        --model-dir|--source)
            [[ $# -ge 2 && -n "$2" ]] || die "Missing value for $1"
            case "$1" in
                --model-dir) model=$2 ;;
                --source) source_name=$2 ;;
            esac
            shift 2 ;;
        *) die "Unknown option $1. See --help." ;;
    esac
done
case "$source_name" in auto|hf|modelscope|local) ;; *) die "Invalid --source";; esac
[[ $(uname -sm) == 'Linux x86_64' ]] || die 'Use a Linux x86_64 NVIDIA GPU instance.'
. "$(dirname -- "${BASH_SOURCE[0]}")/tools/cloud-paths.sh"
if [[ -n "$model" ]]; then
    model=$(realpath -m -- "$model")
    require_external "$model"
fi
cd "$LUMINE_APP_DIR"
printf '\n[1/4] 检查项目文件\nServer: %s\nData: %s\n' "$PWD" "$LUMINE_DATA_DIR"
for asset in sash/server.py sash/assets/default_prompt.txt pyproject.toml README.md LICENSE install.sh start.sh start-auto.sh \
             start-cloud.sh run.sh tools/deploy-env.sh tools/prepare_model.py docs/Server环境工具与安装命令.txt; do
    [[ -f "$asset" ]] || die "Incomplete Server checkout. Missing $asset."
done
ID= VERSION_ID=
if [[ -r /etc/os-release ]]; then . /etc/os-release; fi
printf '\n[2/4] 系统工具和 GPU 检查   %s %s\n' "$ID" "$VERSION_ID"
missing=()
for cmd in git curl tar gzip flock tmux python3 pkg-config; do
    if ! command -v "$cmd" >/dev/null; then
        if [[ "$cmd" == flock ]]; then missing+=(util-linux); else missing+=("$cmd"); fi
    fi
done
if ! command -v gcc >/dev/null || ! command -v g++ >/dev/null || ! command -v make >/dev/null; then
    missing+=(build-essential)
fi
if [[ ! -s /etc/ssl/certs/ca-certificates.crt ]]; then missing+=(ca-certificates); fi
if ! /usr/bin/python3 -B -c 'import venv,ensurepip' 2>/dev/null; then missing+=(python3-venv); fi
printf 'Missing OS packages: %s\n' "${missing[*]:-none}"
df -h / "$(dirname "$LUMINE_DATA_DIR")" 2>/dev/null || true
if command -v nvcc >/dev/null; then nvcc --version | tail -n 1 || true; else echo 'nvcc missing from PATH. Installer will probe CUDA locations.'; fi
command -v nvidia-smi >/dev/null || die 'NVIDIA driver/GPU not visible. Select a GPU-enabled instance. No driver will be replaced.'
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv || die 'Check cloud GPU access.'
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)
if [[ "$driver" =~ ^([0-9]+)\. ]] && (( BASH_REMATCH[1] < 580 )); then
    die 'CUDA 13 requires driver branch 580 or newer. Select a compatible host image.'
fi
if caps=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits 2>/dev/null) &&
        [[ "$caps" =~ ^[0-9]+\.[0-9]+$ ]]; then
    case "$caps" in 8.9|9.0|12.0) ;; *) die "Unsupported CUDA capability $caps. Expected SM89, SM90 or SM120." ;; esac
fi
if (( check )); then
    if [[ -f "$cache/launch.env" ]]; then . "$cache/launch.env"; fi
    model=${model:-${LUMINE_MODEL_PATH:-$LUMINE_DATA_DIR/models/Lumine2}}
    require_external "$model"
    printf 'Model: %s\n' "$model"
    py="$LUMINE_DATA_DIR/.venv/bin/python"
    if [[ -x "$py" ]]; then
        "$py" -V
        "$py" -B -m pip check
        "$py" -B tools/prepare_model.py --check --model-dir "$model"
        if [[ "$model" == "${LUMINE_MODEL_PATH:-}" && -n "${LUMINE_APPROVED_VERSION:-}" ]]; then
            check_release --base "$model" --approved "$LUMINE_APPROVED_VERSION" || die 'Approved model changed.'
        fi
    else
        echo 'Server Python environment not yet installed.'
    fi
    echo 'Preflight only. No installation, update or server launch.'
    exit 0
fi
# Lock the directory itself without writing a lockfile inside the code checkout.
exec 9< "$PWD"
lock_server() { flock -n 9 || die 'Deployment or run.sh is active. Stop it manually before updating.'; }
if command -v flock >/dev/null; then lock_server; fi
# Also recognize pre-existing launchers that do not hold the directory lock.
for proc in /proc/[0-9]*; do
    [[ "$(readlink "$proc/cwd" 2>/dev/null || true)" == "$PWD" ]] || continue
    if grep -Fzxq 'sash.server' "$proc/cmdline" 2>/dev/null; then
        die "Server PID ${proc##*/} is active. Stop it manually before updating."
    fi
done
mkdir -p -- "$LUMINE_DATA_DIR" "$TMPDIR" ||
    die 'Choose a writable external path with LUMINE_DATA_DIR.'
if ((${#missing[@]})); then
    [[ "$ID" == ubuntu && ( "$VERSION_ID" == 22.04 || "$VERSION_ID" == 24.04 ) ]] ||
        die "Install missing packages first, or use Ubuntu 22.04/24.04."
    elevate=()
    if (( EUID != 0 )); then
        command -v sudo >/dev/null || die 'Root or sudo required for missing packages.'
        elevate=(sudo)
    fi
    "${elevate[@]}" apt-get update
    "${elevate[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y "${missing[@]}"
    lock_server
fi
exec bash tools/deploy-env.sh "$model" "$source_name" "$repair"
