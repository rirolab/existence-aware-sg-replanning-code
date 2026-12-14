#!/usr/bin/env bash
set -euo pipefail

# Stops only PVSG servers recorded by start_perception_servers.sh.
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
package_dir="$(cd -- "$script_dir/.." && pwd)"
# shellcheck source=internal/runtime_profile.sh
source "$script_dir/internal/runtime_profile.sh"
pvsg_load_profile_arg "$@"
shift "$PVSG_PROFILE_ARG_COUNT"
foundation_only=0
if [[ "${1:-}" == --foundation-only ]]; then foundation_only=1; shift; fi
[[ $# -eq 0 ]] || { echo "usage: $0 [--profile local|workstation] [--foundation-only]" >&2; exit 2; }
state_dir="${PVSG_SERVICE_STATE_DIR:-$package_dir/outputs/services}"
stop_server() {
  local name="$1" pid_file="$2" module="$3"
  [[ -f "$pid_file" ]] || { echo "$name: 실행 중 아님"; return; }
  local pid; pid="$(<"$pid_file")"
  [[ "$pid" =~ ^[1-9][0-9]*$ && "$pid" -gt 1 ]] || { echo "$name: 잘못된 PID 파일" >&2; return 1; }
  if kill -0 "$pid" 2>/dev/null && ps -p "$pid" -o args= | grep -Fq "$module"; then
    kill "$pid"; echo "$name 종료: PID $pid"
    for _ in {1..100}; do
      if ! kill -0 "$pid" 2>/dev/null || ! ps -p "$pid" -o args= | grep -Fq "$module"; then break; fi
      sleep 0.1
    done
    if kill -0 "$pid" 2>/dev/null && ps -p "$pid" -o args= | grep -Fq "$module"; then
      echo "$name 종료 대기 시간 초과: PID 파일을 유지합니다." >&2; return 1
    fi
  else
    echo "$name: 이전 PID 파일만 남아 제거"
  fi
  rm -f "$pid_file"
}
stop_server 'foundation 모델 서버' "$state_dir/foundation.pid" 'probabilistic_voxel_sg.perception.online.server'
if [[ "$foundation_only" == 1 ]]; then exit 0; fi
stop_server 'MASA 추적 서버' "$state_dir/masa.pid" 'probabilistic_voxel_sg.perception.online.masa_server'
rm -f "$state_dir/perception_scene_config"
