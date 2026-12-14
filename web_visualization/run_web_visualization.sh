#!/usr/bin/env bash
# Run the read-only scene graph web server with an already sourced ROS 2.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ros_setup="${PVSG_ROS_SETUP:-/opt/ros/${PVSG_ROS_DISTRO:-humble}/setup.bash}"
if [[ ! -f "$ros_setup" ]]; then
  echo "[pvsg-web] ROS 2 setup not found: $ros_setup" >&2
  exit 1
fi
set +u
source "$ros_setup"
set -u

export PYTHONPATH="$(cd -- "$script_dir/.." && pwd):$(cd -- "$script_dir/../src" && pwd):${PYTHONPATH:-}"
clock_args=()
case "${PVSG_USE_SIM_TIME:-false}" in
  true|1) clock_args+=(--use-sim-time) ;;
  false|0) ;;
  *) echo "PVSG_USE_SIM_TIME must be true/false or 1/0" >&2; exit 2 ;;
esac
exec "${PVSG_ROS_PYTHON:-python3}" "$script_dir/server.py" \
  --host "${PVSG_WEB_HOST:-0.0.0.0}" \
  --port "${PVSG_WEB_PORT:-8091}" \
  --max-points "${PVSG_WEB_MAX_POINTS:-6000}" \
  --live-rgb-topic "${PVSG_WEB_LIVE_RGB_TOPIC:-${PVSG_RGB_TOPIC:-/oak/rgb/image_rect/compressed}}" \
  --camera-info-topic "${PVSG_WEB_CAMERA_INFO_TOPIC:-/oak/rgb/camera_info_rect}" \
  "${clock_args[@]}" "$@"
