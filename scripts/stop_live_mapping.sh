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
  pid_file="${PVSG_SERVICE_STATE_DIR:-$package_dir/outputs/services}/mapping.pid"
  if [[ ! -f "$pid_file" ]]; then
    echo 'mapping 알고리즘: 실행 중 아님'
    exit 0
  fi
  pid="$(<"$pid_file")"
  [[ "$pid" =~ ^[1-9][0-9]*$ ]] || { echo '잘못된 mapping PID 파일' >&2; exit 1; }
  if kill -0 "$pid" 2>/dev/null; then
    ps -p "$pid" -o args= | grep -Fq -- '-m probabilistic_voxel_sg.runtime.node' || {
      echo 'PID가 mapping 프로세스가 아니므로 종료하지 않습니다.' >&2; exit 1;
    }
    kill "$pid"
    for ((attempt=0; attempt<100; attempt++)); do
      process_state="$(ps -p "$pid" -o stat= || true)"
      [[ -z "$process_state" || "$process_state" == Z* ]] && break
      sleep 0.2
    done
    if [[ -n "$process_state" && "$process_state" != Z* ]]; then
      echo 'mapping 종료 시간 초과. 강제 종료하지 않습니다.' >&2; exit 1
    fi
    echo "mapping 알고리즘 종료: PID $pid"
  else
    echo 'mapping 알고리즘: 이전 PID 파일만 남아 제거'
  fi
  if [[ -f "$pid_file" && "$(<"$pid_file")" == "$pid" ]]; then rm -f "$pid_file"; fi
  exit 0
fi

pvsg_require_docker
container_name="pvsg_object_belief_algorithm"
if [[ -z "$(docker ps -q --filter "name=^/${container_name}$")" ]]; then
  echo 'mapping 알고리즘: 실행 중 아님'
  exit 0
fi
docker stop --time 3 "$container_name" >/dev/null
echo 'mapping 알고리즘 종료 완료'
