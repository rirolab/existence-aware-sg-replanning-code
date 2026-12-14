#!/usr/bin/env bash
set -euo pipefail

# Usage: start_live_system.sh [--profile local|workstation] [--input-config NAME] [scene-config.json]
# Runs mapping only. Start resident perception servers separately first.
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
package_dir="$(cd -- "$script_dir/.." && pwd)"
# shellcheck source=internal/runtime_profile.sh
source "$script_dir/internal/runtime_profile.sh"
pvsg_load_profile_arg "$@"
shift "$PVSG_PROFILE_ARG_COUNT"
input_config="${PVSG_INPUT_CONFIG:-live_oak_rectified}"
if [[ "${1:-}" == "--input-config" ]]; then
  [[ -n "${2:-}" ]] || { echo "--input-config requires a name" >&2; exit 2; }
  input_config="$2"
  shift 2
fi
pvsg_load_input_config "$input_config"
scene_config="${1:-${PVSG_SCENE_CONFIG:-$package_dir/configs/scenes/eval2_t08.json}}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ ! -f "$scene_config" ]]; then
  echo "scene config not found: $scene_config" >&2
  exit 2
fi
scene_config="$(realpath "$scene_config")"
check_only=0
if [[ "${1:-}" == --check-only ]]; then check_only=1; shift; fi
check_port() {
  local name="$1" port="$2"
  if ! (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
    echo "$name 서버(port $port)가 없습니다. 먼저 실행하세요:" >&2
    echo "  ./scripts/start_perception_servers.sh $scene_config" >&2
    exit 1
  fi
}

check_port 'MASA 추적' "${PVSG_MASA_PORT:-15992}"
check_port 'foundation 모델' "${PVSG_PERCEPTION_PORT:-15991}"
if [[ "$check_only" == 1 ]]; then
  if [[ "$PVSG_ROS_RUNTIME" == host ]]; then pvsg_source_ros; else pvsg_require_docker; fi
  echo 'mapping 사전 검사 완료 (프로세스 변경 없음)'
  exit 0
fi

echo '== 알고리즘 실행 =='
echo "runtime: $PVSG_PROFILE ($PVSG_ROS_RUNTIME)"
echo "input: $PVSG_INPUT_CONFIG (rgb=$PVSG_RGB_TOPIC, depth=$PVSG_DEPTH_TOPIC, info=$PVSG_CAMERA_INFO_TOPIC)"
echo '모델 서버 연결 완료. RGB-D 입력을 기다립니다. bag 또는 실제 OAK를 시작하세요.'
echo '종료: Ctrl+C 또는 ./scripts/stop_live_mapping.sh'
export PVSG_SCENE_CONFIG="$(realpath "$scene_config")"
state_dir="${PVSG_SERVICE_STATE_DIR:-$package_dir/outputs/services}"
mkdir -p "$state_dir"
planning_config="$package_dir/configs/planning/$(basename "${scene_config%.json}").yaml"
if [[ "$(basename "$scene_config")" == scene.json && -f "$(dirname "$scene_config")/planning.yaml" ]]; then
  planning_config="$(dirname "$scene_config")/planning.yaml"
fi
record_planning_config() {
  if [[ -f "$planning_config" ]]; then
    printf '%s\n' "$planning_config" >"$state_dir/current_planning_config"
  else
    # Never silently reuse the previous scene's planning file.
    printf '\n' >"$state_dir/current_planning_config"
  fi
}
export PVSG_SERVICE_STATE_DIR="$state_dir"
if [[ "$PVSG_ROS_RUNTIME" == docker ]]; then
  pvsg_require_docker
  mapping_container="pvsg_object_belief_algorithm"
  if [[ -n "$(docker ps -q --filter "name=^/${mapping_container}$")" ]]; then
    echo "mapping 알고리즘이 이미 실행 중입니다: $mapping_container" >&2
    echo "종료: ./scripts/stop_live_mapping.sh --profile $PVSG_PROFILE" >&2
    exit 1
  fi
  stale_mapping_container="$(docker ps -aq --filter "name=^/${mapping_container}$")"
  [[ -z "$stale_mapping_container" ]] || docker rm "$stale_mapping_container" >/dev/null
  record_planning_config
  exec "$script_dir/internal/run_object_belief_algorithm_docker.sh" "$scene_config" "$@"
fi

pid_file="$state_dir/mapping.pid"
if [[ -f "$pid_file" ]] && kill -0 "$(<"$pid_file")" 2>/dev/null; then
  echo "mapping 알고리즘이 이미 실행 중입니다: PID $(<"$pid_file")" >&2
  exit 1
fi
record_planning_config
"$script_dir/internal/run_object_belief_algorithm.sh" "$@" & mapping_pid=$!
printf '%s\n' "$mapping_pid" >"$pid_file"
cleanup() {
  kill "$mapping_pid" 2>/dev/null || true
  wait "$mapping_pid" 2>/dev/null || true
  # A late launcher cleanup must never remove a newer mapper's PID record.
  if [[ -f "$pid_file" && "$(<"$pid_file")" == "$mapping_pid" ]]; then rm -f "$pid_file"; fi
}
trap cleanup EXIT INT TERM
# Persist the exact launcher context so web restarts do not silently drop flags.
"${PVSG_ROS_PYTHON:-python3}" - "$state_dir/mapping_launch.json" "$mapping_pid" "$PVSG_PROFILE" "$PVSG_INPUT_CONFIG" "$@" <<'PY'
import json, os, sys, tempfile
from pathlib import Path
path = Path(sys.argv[1])
payload = dict(pid=int(sys.argv[2]), profile=sys.argv[3], input_config=sys.argv[4], args=sys.argv[5:])
with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
    json.dump(payload, stream)
    temporary = stream.name
os.replace(temporary, path)
PY
wait "$mapping_pid"
