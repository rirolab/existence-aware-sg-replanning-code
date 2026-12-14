#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
package_dir="$(cd -- "$script_dir/.." && pwd)"
# shellcheck source=internal/runtime_profile.sh
source "$script_dir/internal/runtime_profile.sh"
pvsg_load_profile_arg "$@"
shift "$PVSG_PROFILE_ARG_COUNT"
[[ $# -eq 0 ]] || { echo "usage: $0 [--profile local|workstation]" >&2; exit 2; }

if [[ "$PVSG_ROS_RUNTIME" == host ]]; then
  pid_file="${PVSG_SERVICE_STATE_DIR:-$package_dir/outputs/services}/rosbag.pid"
  if [[ ! -f "$pid_file" ]]; then
    echo 'rosbag 입력: 실행 중 아님'
    exit 0
  fi
  pid="$(<"$pid_file")"
  if kill -0 "$pid" 2>/dev/null && ps -p "$pid" -o args= | grep -Fq 'ros2 bag play'; then
    kill "$pid"
    echo "rosbag 입력 종료: PID $pid"
  else
    echo 'rosbag 입력: 이전 PID 파일만 남아 제거'
  fi
  rm -f "$pid_file"
  exit 0
fi

pvsg_require_docker
container_name="pvsg_rosbag_input"
if [[ -z "$(docker ps -q --filter "name=^/${container_name}$")" ]]; then
  echo 'rosbag 입력: 실행 중 아님'
  exit 0
fi
docker stop --time 3 "$container_name" >/dev/null
echo 'rosbag 입력 종료 완료'
