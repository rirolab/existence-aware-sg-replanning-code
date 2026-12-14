#!/usr/bin/env bash
set -euo pipefail

# Usage: start_perception_servers.sh [--profile workstation] [--foundation-only|--restart-foundation] [scene-config.json]
# Starts resident MASA and foundation-model servers once. They stay alive while
# bags and the mapping algorithm are stopped/restarted.
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
package_dir="$(cd -- "$script_dir/.." && pwd)"
# shellcheck source=internal/runtime_profile.sh
source "$script_dir/internal/runtime_profile.sh"
pvsg_load_profile_arg "$@"
shift "$PVSG_PROFILE_ARG_COUNT"
foundation_only=0
restart_foundation=0
case "${1:-}" in
  --foundation-only) foundation_only=1; shift ;;
  --restart-foundation) foundation_only=1; restart_foundation=1; shift ;;
esac
[[ $# -le 1 && "${1:-}" != --* ]] || {
  echo "usage: $0 [--profile local|workstation] [--foundation-only|--restart-foundation] [scene.json]" >&2; exit 2;
}
scene_config="${1:-${PVSG_SCENE_CONFIG:-$package_dir/configs/scenes/eval2_t08.json}}"
[[ -f "$scene_config" ]] || { echo "scene config not found: $scene_config" >&2; exit 2; }

state_dir="${PVSG_SERVICE_STATE_DIR:-$package_dir/outputs/services}"
mkdir -p "$state_dir"
masa_port="${PVSG_MASA_PORT:-15992}"
perception_port="${PVSG_PERCEPTION_PORT:-15991}"
echo "runtime profile: $PVSG_PROFILE"

is_running() {
  local pid_file="$1" module="$2"
  [[ -f "$pid_file" ]] || return 1
  local pid; pid="$(<"$pid_file")"
  kill -0 "$pid" 2>/dev/null && ps -p "$pid" -o args= | grep -Fq "$module"
}
adopt_running() {
  local pid_file="$1" pattern="$2" pid
  pid="$(pgrep -f "$pattern" | head -n 1 || true)"
  [[ -n "$pid" ]] || return 1
  printf '%s\n' "$pid" >"$pid_file"
}
port_is_busy() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
wait_for_log() {
  local pid="$1" log_file="$2" ready_text="$3" service_name="$4"
  for _ in $(seq 1 180); do
    grep -Fq "$ready_text" "$log_file" && return 0
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "$service_name 서버가 시작 중 종료되었습니다:" >&2
      cat "$log_file" >&2
      return 1
    fi
    sleep 0.5
  done
  echo "$service_name 서버 준비 시간이 초과했습니다. 로그: $log_file" >&2
  return 1
}
wait_for_http() {
  local pid="$1" url="$2" service_name="$3"
  for _ in $(seq 1 720); do
    curl -fsS "$url" >/dev/null 2>&1 && return 0
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "$service_name 서버가 시작 중 종료되었습니다." >&2
      return 1
    fi
    sleep 0.5
  done
  echo "$service_name 서버 준비 시간이 초과했습니다." >&2
  return 1
}

scene_config="$(realpath "$scene_config")"
scene_marker="$state_dir/perception_scene_config"
if [[ -f "$scene_marker" && "$(<"$scene_marker")" != "$scene_config" ]]; then
  if is_running "$state_dir/foundation.pid" 'probabilistic_voxel_sg.perception.online.server'; then
    echo "resident 모델 재사용: 새 mapper가 요청별 vocabulary와 새 tracking session을 전달합니다."
  fi
fi

if [[ "$foundation_only" == 0 ]]; then
masa_pid_file="$state_dir/masa.pid"; masa_log="$state_dir/masa.log"
echo '== MASA 추적 모델 =='
if is_running "$masa_pid_file" 'probabilistic_voxel_sg.perception.online.masa_server'; then
  echo "이미 실행 중: PID $(<"$masa_pid_file"), port $masa_port"
elif adopt_running "$masa_pid_file" "probabilistic_voxel_sg\\.perception\\.online\\.masa_server.*--port[[:space:]]+$masa_port"; then
  echo "기존 MASA 서버 재사용: PID $(<"$masa_pid_file"), port $masa_port"
elif port_is_busy "$masa_port"; then
  echo "port $masa_port is already in use by a non-PVSG process. Stop it, then retry." >&2; exit 1
else
  "$script_dir/internal/run_live_masa_tracker.sh" >"$masa_log" 2>&1 & masa_pid=$!
  printf '%s\n' "$masa_pid" >"$masa_pid_file"
  wait_for_log "$masa_pid" "$masa_log" 'live MASA tracking server ready' 'MASA 추적' || exit 1
  echo "준비 완료: PID $masa_pid, port $masa_port"
fi
else
  port_is_busy "$masa_port" || { echo "MASA 서버가 필요합니다. 먼저 전체 perception 서버를 시작하세요." >&2; exit 1; }
  echo "MASA·냉장고 VLM 유지: foundation 서버만 처리합니다."
fi

if [[ "$restart_foundation" == 1 ]]; then
  "$script_dir/stop_perception_servers.sh" --profile "$PVSG_PROFILE" --foundation-only
fi

perception_pid_file="$state_dir/foundation.pid"; perception_log="$state_dir/foundation.log"
echo '== GroundingDINO · MobileSAM · DINOv3 =='
if is_running "$perception_pid_file" 'probabilistic_voxel_sg.perception.online.server'; then
  echo "이미 실행 중: PID $(<"$perception_pid_file"), port $perception_port"
elif adopt_running "$perception_pid_file" "probabilistic_voxel_sg\\.perception\\.online\\.server.*--port[[:space:]]+$perception_port"; then
  echo "기존 foundation 서버 재사용: PID $(<"$perception_pid_file"), port $perception_port"
elif port_is_busy "$perception_port"; then
  echo "port $perception_port is already in use by a non-PVSG process. Stop it, then retry." >&2; exit 1
else
  "$script_dir/internal/run_live_foundation_models.sh" "$scene_config" >"$perception_log" 2>&1 & perception_pid=$!
  printf '%s\n' "$perception_pid" >"$perception_pid_file"
  wait_for_log "$perception_pid" "$perception_log" 'live foundation-model server ready' 'foundation 모델' || exit 1
  echo "준비 완료: PID $perception_pid, port $perception_port"
fi

printf '%s\n' "$scene_config" >"$scene_marker"
echo '== 모델 서버 준비 완료 =='
echo "logs: $state_dir"
