#!/usr/bin/env bash
set -euo pipefail

# Usage: run_object_belief_algorithm_docker.sh [scene-config.json]
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
package_dir="$(cd -- "$script_dir/../.." && pwd)"
ros_image="${PVSG_ROS_IMAGE:-eva-humble:local}"
scene_config="${1:-${PVSG_SCENE_CONFIG:-$package_dir/configs/scenes/eval2_t08.json}}"
if [[ $# -gt 0 ]]; then shift; fi
scene_config="$(realpath "$scene_config")"
if [[ ! -f "$scene_config" ]]; then
  echo "scene config not found: $scene_config" >&2
  exit 2
fi
debug_output_root="${PVSG_DEBUG_OUTPUT_ROOT:-$package_dir/pvsg_debug_runs}"
mkdir -p "$debug_output_root"
debug_output_root="$(realpath "$debug_output_root")"
exec docker run --rm -i --init --network host \
  --name pvsg_object_belief_algorithm \
  -e ROS_DOMAIN_ID="${PVSG_ROS_DOMAIN_ID:-91}" \
  -e HOME=/tmp \
  -e ROS_LOG_DIR=/tmp/ros_logs \
  -e PVSG_SCENE_CONFIG="$scene_config" \
  -e PVSG_RGB_TOPIC="${PVSG_RGB_TOPIC:-/oak/rgb/image_rect/compressed}" \
  -e PVSG_RGB_INPUT_GEOMETRY="${PVSG_RGB_INPUT_GEOMETRY:-rect}" \
  -e PVSG_DEPTH_TOPIC="${PVSG_DEPTH_TOPIC:-/oak/stereo/image_raw}" \
  -e PVSG_CAMERA_INFO_TOPIC="${PVSG_CAMERA_INFO_TOPIC:-/oak/rgb/camera_info_rect}" \
  -e PVSG_FIXED_FRAME="${PVSG_FIXED_FRAME:-base_link}" \
  -e PVSG_CAMERA_FRAME="${PVSG_CAMERA_FRAME:-oak_rgb_camera_optical_frame}" \
  -e PVSG_PERCEPTION_HOST="${PVSG_PERCEPTION_HOST:-127.0.0.1}" \
  -e PVSG_PERCEPTION_PORT="${PVSG_PERCEPTION_PORT:-15991}" \
  -e PVSG_PERCEPTION_TIMEOUT_S="${PVSG_PERCEPTION_TIMEOUT_S:-3.0}" \
  -e PVSG_STARTUP_OBSERVATION_BUFFER="${PVSG_STARTUP_OBSERVATION_BUFFER:-0}" \
  -e PVSG_STARTUP_OBSERVATION_BUFFER_MAX_FRAMES="${PVSG_STARTUP_OBSERVATION_BUFFER_MAX_FRAMES:-16}" \
  -e PVSG_STARTUP_OBSERVATION_BUFFER_MAX_MEMORY_MB="${PVSG_STARTUP_OBSERVATION_BUFFER_MAX_MEMORY_MB:-128}" \
  -e PVSG_STARTUP_RGBD_BUFFER_MAX_FRAMES="${PVSG_STARTUP_RGBD_BUFFER_MAX_FRAMES:-128}" \
  -e PVSG_STARTUP_RGBD_BUFFER_MAX_MEMORY_MB="${PVSG_STARTUP_RGBD_BUFFER_MAX_MEMORY_MB:-256}" \
  -e PVSG_STARTUP_OBJECT_STATIC_CONFIRMED="${PVSG_STARTUP_OBJECT_STATIC_CONFIRMED:-0}" \
  -e PVSG_OBJECT_EXISTENCE_CONFIG="${PVSG_OBJECT_EXISTENCE_CONFIG:-$package_dir/configs/belief/object_existence.json}" \
  -e PVSG_OBJECT_REFERENCE_CONFIG="${PVSG_OBJECT_REFERENCE_CONFIG:-$package_dir/configs/mapping/object_reference.json}" \
  -e PVSG_OBJECT_DEPTH_BELIEF_CONFIG="${PVSG_OBJECT_DEPTH_BELIEF_CONFIG:-}" \
  -e PVSG_DEBUG_IMAGES="${PVSG_DEBUG_IMAGES:-0}" \
  -e PVSG_FOREGROUND_OCCLUSION_CONFIG="${PVSG_FOREGROUND_OCCLUSION_CONFIG:-$package_dir/configs/perception/foreground_occlusion.yaml}" \
  -e PVSG_DEBUG_OUTPUT_ROOT="$debug_output_root" \
  -v "$package_dir:$package_dir:ro" \
  -v "$(dirname -- "$scene_config"):$(dirname -- "$scene_config"):ro" \
  -v "$debug_output_root:$debug_output_root" \
  "$ros_image" bash "$package_dir/scripts/internal/run_object_belief_algorithm.sh" "$@"
