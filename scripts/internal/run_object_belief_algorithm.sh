#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
package_dir="$(cd -- "$script_dir/../.." && pwd)"
# shellcheck source=runtime_profile.sh
source "$script_dir/runtime_profile.sh"
pvsg_source_ros
export PYTHONPATH="$package_dir/src:${PYTHONPATH:-}"

debug_image_args=()
case "${PVSG_DEBUG_IMAGES:-0}" in
  0|false|FALSE|off|OFF) debug_image_args+=(--disable-debug-images) ;;
  1|true|TRUE|on|ON) debug_image_args+=(--save-debug-images) ;;
  *) echo "PVSG_DEBUG_IMAGES must be 0/1, false/true, or off/on" >&2; exit 2 ;;
esac

startup_buffer_args=()
case "${PVSG_STARTUP_OBSERVATION_BUFFER:-0}" in
  0|false|FALSE|off|OFF) ;;
  1|true|TRUE|on|ON)
    startup_buffer_args+=(--startup-observation-buffer
      --startup-observation-buffer-max-frames "${PVSG_STARTUP_OBSERVATION_BUFFER_MAX_FRAMES:-16}"
      --startup-observation-buffer-max-memory-mb "${PVSG_STARTUP_OBSERVATION_BUFFER_MAX_MEMORY_MB:-128}"
      --startup-rgbd-buffer-max-frames "${PVSG_STARTUP_RGBD_BUFFER_MAX_FRAMES:-128}"
      --startup-rgbd-buffer-max-memory-mb "${PVSG_STARTUP_RGBD_BUFFER_MAX_MEMORY_MB:-256}") ;;
  *) echo "PVSG_STARTUP_OBSERVATION_BUFFER must be 0/1, false/true, or off/on" >&2; exit 2 ;;
esac

likelihood_args=(--object-existence-config "${PVSG_OBJECT_EXISTENCE_CONFIG:-$package_dir/configs/belief/object_existence.json}"
  --object-reference-config "${PVSG_OBJECT_REFERENCE_CONFIG:-$package_dir/configs/mapping/object_reference.json}")
case "${PVSG_STARTUP_OBJECT_STATIC_CONFIRMED:-0}" in
  1|true|on) likelihood_args+=(--startup-object-static-confirmed) ;;
  0|false|off) ;;
  *) echo "PVSG_STARTUP_OBJECT_STATIC_CONFIRMED must be 0/1, false/true, or off/on" >&2; exit 2 ;;
esac
if [[ -n "${PVSG_OBJECT_DEPTH_BELIEF_CONFIG:-}" ]]; then
  likelihood_args+=(--object-depth-belief-config "$PVSG_OBJECT_DEPTH_BELIEF_CONFIG")
fi

exec "${PVSG_ROS_PYTHON:-python3}" -m probabilistic_voxel_sg.runtime.node \
  --voxel-size-m "${PVSG_VOXEL_SIZE_M:-0.01}" \
  --scene-config "${PVSG_SCENE_CONFIG:?PVSG_SCENE_CONFIG is required}" \
  --registration-config "${PVSG_REGISTRATION_CONFIG:-$package_dir/configs/registration/candidate_policy.yaml}" \
  --robot-head-config "$package_dir/configs/geometry/robot_head_exclusion.yaml" \
  --workspace-calibration-config "$package_dir/configs/geometry/workspace_calibration.yaml" \
  --spatial-relation-config "$package_dir/configs/scene_graph/spatial_relations.yaml" \
  --instance-depth-component-config "$package_dir/configs/geometry/instance_depth_component.yaml" \
  --robot-body-config "$package_dir/configs/geometry/robot_body_occlusion.yaml" \
  --foreground-occlusion-config "${PVSG_FOREGROUND_OCCLUSION_CONFIG:-$package_dir/configs/perception/foreground_occlusion.yaml}" \
  --debug-output-root "${PVSG_DEBUG_OUTPUT_ROOT:-$package_dir/pvsg_debug_runs}" \
  --rgb-topic "${PVSG_RGB_TOPIC:-/oak/rgb/image_rect/compressed}" \
  --rgb-input-geometry "${PVSG_RGB_INPUT_GEOMETRY:-rect}" \
  --depth-topic "${PVSG_DEPTH_TOPIC:-/oak/stereo/image_raw}" \
  --camera-info-topic "${PVSG_CAMERA_INFO_TOPIC:-/oak/rgb/camera_info_rect}" \
  --fixed-frame "${PVSG_FIXED_FRAME:-base_link}" \
  --camera-frame "${PVSG_CAMERA_FRAME:-oak_rgb_camera_optical_frame}" \
  --perception-host "${PVSG_PERCEPTION_HOST:-127.0.0.1}" \
  --perception-port "${PVSG_PERCEPTION_PORT:-15991}" \
  --perception-timeout-s "${PVSG_PERCEPTION_TIMEOUT_S:-3.0}" \
  "${debug_image_args[@]}" \
  "${likelihood_args[@]}" \
  "${startup_buffer_args[@]}" \
  "$@"
