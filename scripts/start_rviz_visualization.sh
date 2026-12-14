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
  pvsg_source_ros
  exec rviz2 -d "$package_dir/rviz/pvsg_object_belief_replay.rviz"
fi
pvsg_require_docker

xhost +si:localuser:root >/dev/null
cleanup() {
  xhost -si:localuser:root >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

exec docker run --rm -it --network host \
  --name pvsg_object_belief_rviz \
  -e ROS_DOMAIN_ID="${PVSG_ROS_DOMAIN_ID:-91}" \
  -e DISPLAY="${DISPLAY:-:0}" \
  -e QT_X11_NO_MITSHM=1 \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v "$package_dir:$package_dir:ro" \
  "${PVSG_ROS_IMAGE:-eva-humble:local}" bash -lc \
  "source /opt/ros/humble/setup.bash && rviz2 -d '$package_dir/rviz/pvsg_object_belief_replay.rviz'"
