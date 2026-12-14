#!/usr/bin/env bash
# Run the scene graph web server inside the ROS 2 Humble image.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
package_dir="$(cd -- "$script_dir/.." && pwd)"
exec docker run --rm -it --network host --ipc host \
  --name pvsg_web_visualization \
  -e ROS_DOMAIN_ID="${PVSG_ROS_DOMAIN_ID:-91}" \
  -e PVSG_USE_SIM_TIME="${PVSG_USE_SIM_TIME:-false}" \
  -e PVSG_WEB_HOST="${PVSG_WEB_HOST:-0.0.0.0}" \
  -e PVSG_WEB_PORT="${PVSG_WEB_PORT:-8091}" \
  -e PVSG_WEB_MAX_POINTS="${PVSG_WEB_MAX_POINTS:-6000}" \
  -e PVSG_WEB_LIVE_RGB_TOPIC="${PVSG_WEB_LIVE_RGB_TOPIC:-${PVSG_RGB_TOPIC:-/oak/rgb/image_rect/compressed}}" \
  -e PVSG_WEB_CAMERA_INFO_TOPIC="${PVSG_WEB_CAMERA_INFO_TOPIC:-/oak/rgb/camera_info_rect}" \
  -v "$package_dir:$package_dir:ro" \
  "${PVSG_ROS_IMAGE:-eva-humble:local}" bash -lc \
  "source /opt/ros/humble/setup.bash && exec '$script_dir/run_web_visualization.sh' \"\$@\"" \
  bash "$@"
