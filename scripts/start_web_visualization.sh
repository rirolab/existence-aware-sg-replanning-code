#!/usr/bin/env bash
# Start the read-only browser view of the scene graph (http://127.0.0.1:8091).
# Usage: start_web_visualization.sh [--profile local|workstation] [--input-config NAME]
set -euo pipefail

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
export PVSG_USE_SIM_TIME="${PVSG_USE_SIM_TIME:-false}"
export PVSG_WEB_CAMERA_INFO_TOPIC="$PVSG_CAMERA_INFO_TOPIC"
if [[ "$PVSG_ROS_RUNTIME" == host ]]; then
  pvsg_source_ros
  exec "$package_dir/web_visualization/run_web_visualization.sh" "$@"
fi
pvsg_require_docker
exec "$package_dir/web_visualization/run_web_visualization_docker.sh" "$@"
