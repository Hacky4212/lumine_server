#!/usr/bin/env bash
# Runtime only. The same lock is held by deploy.sh during updates.
set -euo pipefail
umask 077
unset LUMINE_AUTO_TRIAL
. "$(dirname -- "${BASH_SOURCE[0]}")/tools/cloud-paths.sh"
usage() {
    echo 'Usage: bash run.sh [--foreground] [quest|analysis|balanced|instant|compact]'
    echo 'analysis requests a thought on every turn. Stop the current server before switching.'
    echo 'Trial only: bash run.sh --candidate TRAINING_OUTPUT [preset] (foreground, no saved changes)'
    echo 'SSH terminal: join or start lumine-server. Ctrl+B then d detaches.'
    echo 'Use --foreground to bypass tmux (automatic without a terminal).'
}
foreground=0
trial=
if [[ "${1:-}" == --foreground ]]; then foreground=1; shift; fi
if [[ "${1:-}" == --candidate ]]; then
    [[ -n "${2:-}" ]] || { usage; exit 2; }
    trial=$(realpath -e -- "$2")
    require_external "$trial"
    foreground=1
    shift 2
fi
if (( $# > 1 )); then usage; exit 2; fi
case "${1:-quest}" in
    -h|--help) usage; exit 0 ;;
    quest|analysis|balanced|instant|compact) ;;
    *) usage; exit 2 ;;
esac
fail() { printf 'Cannot start: %s\n' "$*" >&2; exit 1; }

join_console() {
    if [[ -n "${TMUX:-}" ]]; then
        exec tmux switch-client -t "$1"
    fi
    exec tmux attach-session -t "$1"
}

open_console() {
    local session=lumine-server proc tty pane error var
    command -v tmux >/dev/null || fail 'tmux is missing. Run bash deploy.sh or use bash run.sh --foreground.'

    # Older run.sh instances can be in a manually named session (e.g. lumine-deploy).
    # Only follow the server holding this checkout on fd 9, never an unrelated shell.
    for proc in /proc/[0-9]*; do
        [[ "$proc/fd/9" -ef "$LUMINE_APP_DIR" ]] || continue
        grep -Fzxq 'sash.server' "$proc/cmdline" 2>/dev/null || continue
        if grep -Fzxq 'LUMINE_TRIAL=1' "$proc/environ" 2>/dev/null &&
                ! grep -Fzq 'LUMINE_AUTO_TRIAL=' "$proc/environ" 2>/dev/null; then
            fail 'A candidate trial is active. Stop it before starting the normal server.'
        fi
        if [[ "$1" == analysis ]] && ! grep -Fzxq 'cloud-auto-analysis' "$proc/cmdline" 2>/dev/null; then
            fail '已有服务在运行，未切换到 analysis。用 bash run.sh 重连，停服后再执行 bash run.sh analysis。'
        fi
        # Keep stdin on the terminal for attach-session.
        while read -r tty pane <&8; do
            if [[ "$proc/fd/0" -ef "$tty" ]]; then join_console "$pane"; fi
        done 8< <(tmux list-panes -a -F '#{pane_tty} #{pane_id}' 2>/dev/null)
        fail "Server PID ${proc##*/} is active outside this tmux server. Check http://127.0.0.1:8000/health"
    done

    if tmux has-session -t "=$session" 2>/dev/null; then
        # A user may have created the session manually and run this in its shell.
        if [[ -n "${TMUX:-}" && $(tmux display-message -p '#S') == "$session" ]]; then
            return
        fi
        if [[ "$1" == analysis ]]; then
            fail '已有 tmux 会话，未启动 analysis。请用 bash run.sh 重连并检查当前服务。'
        fi
        join_console "=$session"
    fi

    # An existing tmux daemon may predate this SSH login and the chosen data/GPU.
    local -a options=(-d -s "$session" -c "$LUMINE_APP_DIR")
    for var in LUMINE_DATA_DIR PATH LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES MAX_JOBS MODEL_VERSION_MODE; do
        if [[ -v "$var" ]]; then options+=(-e "$var=${!var}"); fi
    done
    # Supply the command at creation time only. If another login wins the race,
    # join its session without sending keystrokes or starting a second process.
    if ! error=$(tmux new-session "${options[@]}" bash -c '
        bash ./run.sh --foreground "$1" || {
            status=$?
            if (( status != 130 )); then
                read -r -p "Server exited ($status). Press Enter to close this window. "
            fi
            exit "$status"
        }
    ' bash "$1" 2>&1); then
        tmux has-session -t "=$session" 2>/dev/null || fail "$error"
        if [[ "$1" == analysis ]]; then
            fail '另一个终端已创建会话，未启动 analysis。请用 bash run.sh 重连并检查当前服务。'
        fi
    fi
    join_console "=$session"
}

if (( ! foreground )) && [[ -t 0 && -t 1 ]]; then
    open_console "${1:-quest}"
fi

# Only the serving process owns the lock, never an attaching SSH client.
exec 9< "$LUMINE_APP_DIR"
flock -n 9 || fail 'Another deployment or server is active in this directory.'
[[ -x "$LUMINE_DATA_DIR/.venv/bin/python" && -s "$cache/launch.env" ]] || fail 'Run bash deploy.sh first.'
cd "$LUMINE_DATA_DIR"
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV MODEL_REPO MODEL_REVISION MODEL_CHECKPOINT LUMINE_MODEL_PATH LUMINE_CUDA_HOME
. .install-cache/launch.env
require_external "${LUMINE_MODEL_PATH:-/}"
[[ -d "${LUMINE_MODEL_PATH:-}" && -x "${LUMINE_CUDA_HOME:-}/bin/nvcc" ]] || fail 'Saved model or CUDA path missing. Run deployment again.'
if [[ -n "$trial" ]]; then
    candidate_settings "$trial"
    export MODEL_VERSION_MODE=full LUMINE_TRIAL=1
    LUMINE_MODEL_PATH=$candidate_path
    printf '临时试跑 %s，未改动日常启动配置。停止后用 bash run.sh 启动正式模型。\n' "$candidate_path"
elif [[ -n "${LUMINE_APPROVED_VERSION:-}" ]]; then
    check_release --base "$LUMINE_MODEL_PATH" --approved "$LUMINE_APPROVED_VERSION" ||
        fail 'Approved model changed. Check its directory or run bash model-release.sh rollback.'
fi
export APP_DIR="$LUMINE_APP_DIR" PYTHON_BIN="$PWD/.venv/bin/python" VENV_DIR="$PWD/.venv" PYTHONNOUSERSITE=1
export CUDA_HOME="$LUMINE_CUDA_HOME" CUDA_PATH="$LUMINE_CUDA_HOME" MODEL_PATH="$LUMINE_MODEL_PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SERVER_HOST=127.0.0.1 PORT=8000
"$PYTHON_BIN" "$APP_DIR/tools/prepare_model.py" --check --model-dir "$MODEL_PATH" || fail 'Incomplete model. Run deployment again.'
mkdir -p logs
unset LUMINE_TRAIN_REQUEST
if [[ -n "$trial" || ! -f "$APP_DIR/tools/train_after_case.py" ]]; then
    exec bash "$APP_DIR/start-auto.sh" "${1:-quest}"
fi
# The checkout lock on fd 9 spans inference, offline training and restart.
# Only a verified case with a completed idle period can request this handoff.
export LUMINE_TRAIN_REQUEST="$cache/train-$$.json"
run_training_worker() {
    PYTHONPATH="$APP_DIR" "$PYTHON_BIN" -B "$APP_DIR/tools/train_after_case.py" "$@"
}
reload_model_settings() {
    unset LUMINE_APPROVED_VERSION LUMINE_RESTORE_VERSION LUMINE_RESTORE_SHA LUMINE_MODEL_PATH
    . .install-cache/launch.env
    require_external "${LUMINE_MODEL_PATH:-/}"
    export MODEL_PATH="$LUMINE_MODEL_PATH"
    saved=$(sha256sum < "$cache/launch.env")
}
previous_model=
saved=$(sha256sum < "$cache/launch.env")
while true; do
    code=0
    bash "$APP_DIR/start-auto.sh" "${1:-quest}" || code=$?
    if [[ "$code" != 85 || ! -f "$LUMINE_TRAIN_REQUEST" || -L "$LUMINE_TRAIN_REQUEST" ]]; then
        if [[ -n "$previous_model" && "$code" != 0 && "$code" != 130 && "$code" != 143 ]]; then
            run_training_worker --restore "$previous_model" "$LUMINE_APPROVED_VERSION" ||
                fail 'Automatic restore failed. Check the saved model and launch settings.'
            export MODEL_VERSION_MODE="$previous_mode"
            previous_model=
            reload_model_settings
            echo '切换后服务未能正常运行，正在恢复上一个模型。'
            continue
        fi
        exit "$code"
    fi
    echo '用例已结束，推理进程已退出，开始单卡离线训练。'
    previous_model=
    result=0
    run_training_worker "${1:-quest}" "${LUMINE_APPROVED_VERSION:-}" "${saved%% *}" || result=$?
    if [[ "$result" == 87 ]]; then
        previous_model=$MODEL_PATH
        previous_mode=${MODEL_VERSION_MODE:-sampled}
        export MODEL_VERSION_MODE=full
        reload_model_settings
        echo '实机验收通过，正在使用新模型启动推理服务。'
    else
        [[ "$result" == 0 ]] || echo '本次训练未完成，继续使用原模型。' >&2
        echo '正在恢复原推理服务，未更改默认模型。'
    fi
done
