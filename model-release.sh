#!/usr/bin/env bash
# Explicit promotion / restore. A trial run never calls this entrypoint.
set -Eeuo pipefail
umask 077
. "$(dirname -- "${BASH_SOURCE[0]}")/tools/cloud-paths.sh"
usage() {
    echo 'bash model-release.sh promote TRAINING_OUTPUT full-sha256-v1:...'
    echo 'bash model-release.sh rollback'
    echo 'Only changes the saved launch settings. Stop the current server first.'
}
fail() { printf 'Model switch cancelled: %s\n' "$*" >&2; exit 1; }
case "${1:-}" in
    --help|-h) usage; exit 0 ;;
    promote) [[ $# == 3 && "$3" =~ ^full-sha256-v1:[a-f0-9]{64}$ ]] || { usage; exit 2; } ;;
    rollback) [[ $# == 1 ]] || { usage; exit 2; } ;;
    *) usage; exit 2 ;;
esac
exec 9< "$LUMINE_APP_DIR"
flock -n 9 || fail 'Another deployment, training or server is active.'
launch="$cache/launch.env"
[[ -s "$launch" && ! -L "$launch" ]] || fail 'No saved launch settings. Run bash deploy.sh first.'
unset LUMINE_MODEL_PATH LUMINE_CUDA_HOME
. "$launch"
staged=$(mktemp "$cache/launch.env.XXXXXXXX")
trap 'rm -f -- "$staged"' EXIT
if [[ "$1" == promote ]]; then
    require_external "$2"
    require_external "${LUMINE_MODEL_PATH:-/}"
    [[ -x "${LUMINE_CUDA_HOME:-}/bin/nvcc" ]] || fail 'Saved CUDA path missing.'
    candidate_settings "$2" "$3"
    # Store the whole previous settings file. Until the atomic rename below
    # even an interrupted promotion keeps the old rollback pointer intact.
    digest=$(sha256sum < "$launch")
    LUMINE_RESTORE_SHA=${digest%% *}
    snapshot="$cache/restore-$LUMINE_RESTORE_SHA.env"
    if [[ ! -e "$snapshot" ]]; then
        cp -- "$launch" "$staged"
        mv -T -- "$staged" "$snapshot"
        staged=$(mktemp "$cache/launch.env.XXXXXXXX")
    fi
    [[ ! -L "$snapshot" ]] && cmp -s "$launch" "$snapshot" || fail 'Damaged restore point.'
    LUMINE_RESTORE_VERSION=$previous_version
    LUMINE_APPROVED_VERSION=$3
    {
        printf 'LUMINE_MODEL_PATH=%q\nLUMINE_CUDA_HOME=%q\n' "$candidate_path" "$LUMINE_CUDA_HOME"
        write_release_fields
    } > "$staged"
else
    [[ "${LUMINE_RESTORE_SHA:-}" =~ ^[a-f0-9]{64}$ && "${LUMINE_RESTORE_VERSION:-}" =~ ^full-sha256-v1:[a-f0-9]{64}$ ]] ||
        fail 'No valid restore point.'
    snapshot="$cache/restore-$LUMINE_RESTORE_SHA.env"
    [[ -f "$snapshot" && ! -L "$snapshot" ]] || fail 'Missing restore point.'
    cp -- "$snapshot" "$staged"
    digest=$(sha256sum < "$staged")
    [[ "${digest%% *}" == "$LUMINE_RESTORE_SHA" ]] || fail 'Restore point changed.'
    restore=$LUMINE_RESTORE_VERSION
    unset LUMINE_MODEL_PATH LUMINE_CUDA_HOME
    . "$staged"
    require_external "${LUMINE_MODEL_PATH:-/}"
    [[ -x "${LUMINE_CUDA_HOME:-}/bin/nvcc" ]] || fail 'Previous CUDA path missing.'
    check_release --base "$LUMINE_MODEL_PATH" --approved "$restore" || fail 'Previous model changed.'
fi
mv -T -- "$staged" "$launch"
trap - EXIT
echo '已更新下次启动配置。未启动服务，运行 bash run.sh 后请核对模型指纹。'
