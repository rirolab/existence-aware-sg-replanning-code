#!/usr/bin/env bash
set -euo pipefail

# Usage: play_rosbag_input.sh [--profile local|workstation] [--input-config NAME] /path/to/bag-directory
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
package_dir="$(cd -- "$script_dir/.." && pwd)"
# shellcheck source=internal/runtime_profile.sh
source "$script_dir/internal/runtime_profile.sh"
pvsg_load_profile_arg "$@"
shift "$PVSG_PROFILE_ARG_COUNT"
input_config="${PVSG_INPUT_CONFIG:-bag_0821_task1_3_raw}"
if [[ "${1:-}" == "--input-config" ]]; then
  [[ -n "${2:-}" ]] || { echo "--input-config requires a name" >&2; exit 2; }
  input_config="$2"
  shift 2
fi
pvsg_load_input_config "$input_config"
bag_dir="${1:?usage: play_rosbag_input.sh /absolute/path/to/bag-directory}"
bag_dir="$(realpath "$bag_dir")"
if [[ ! -d "$bag_dir" ]]; then
  echo "bag not found: $bag_dir" >&2
  exit 2
fi
echo '== rosbag 입력 실행 =='
echo "bag: $bag_dir"
echo "runtime: $PVSG_PROFILE ($PVSG_ROS_RUNTIME)"
echo "input: $PVSG_INPUT_CONFIG (rgb=$PVSG_RGB_TOPIC, depth=$PVSG_DEPTH_TOPIC, info=$PVSG_CAMERA_INFO_TOPIC, joint=${PVSG_HOLDING_JOINT_TOPIC:-/joint_states}, wrist=${PVSG_WRIST_RGB_TOPIC:-disabled})"
echo "종료: Ctrl+C 또는 ./scripts/stop_rosbag_input.sh"
record_bag_context() {
  local state_dir pointer run_dir
  state_dir="${PVSG_SERVICE_STATE_DIR:-$package_dir/outputs/services}"
  pointer="$state_dir/current_run_dir"
  [[ -f "$pointer" ]] || return 0
  run_dir="$(<"$pointer")"
  [[ -d "$run_dir" ]] || return 0
  printf '{\n  "bag_dir": "%s",\n  "play_rate": "%s"\n}\n' \
    "$bag_dir" "${PVSG_BAG_RATE:-1.0}" >"$run_dir/input_bag.json"
  [[ ! -f "$bag_dir/metadata.yaml" ]] || cp "$bag_dir/metadata.yaml" "$run_dir/input_bag_metadata.yaml"
}
play_command="
    set -eo pipefail
    source '${PVSG_ROS_SETUP:-/opt/ros/${PVSG_ROS_DISTRO:-humble}/setup.bash}'
    set -u
    for _ in \$(seq 1 120); do
      if ros2 node list --no-daemon 2>/dev/null | grep -Fxq '/pvsg_live_object_belief'; then break; fi
      sleep 0.5
    done
    ros2 node list --no-daemon 2>/dev/null | grep -Fxq '/pvsg_live_object_belief' || {
      echo 'start the live object-belief algorithm before bag playback' >&2; exit 1;
    }
    exec ros2 bag play '$bag_dir' --topics /tf_static /tf '${PVSG_HOLDING_JOINT_TOPIC:-/joint_states}' \
      '$PVSG_RGB_TOPIC' '$PVSG_DEPTH_TOPIC' '$PVSG_CAMERA_INFO_TOPIC' \
      '${PVSG_WRIST_RGB_TOPIC:-/camera_right/camera_right/color/image_rect_raw/compressed}' \
      '${PVSG_WRIST_DEPTH_TOPIC:-/camera_right/camera_right/depth/image_rect_raw/compressedDepth}' \
      '${PVSG_WRIST_CAMERA_INFO_TOPIC:-/camera_right/camera_right/color/camera_info}' \
      '${PVSG_WRIST_DEPTH_INFO_TOPIC:-/camera_right/camera_right/depth/camera_info}' \
      '${PVSG_WRIST_DEPTH_TO_COLOR_TOPIC:-/camera_right/camera_right/extrinsics/depth_to_color}' \
      --rate '${PVSG_BAG_RATE:-1.0}'
"
if [[ "$PVSG_ROS_RUNTIME" == docker ]]; then
  pvsg_require_docker
  docker_terminal_args=(-i)
  if [[ -t 0 && -t 1 ]]; then
    # ros2 bag play only enables Space/arrow controls when its stdin is a TTY.
    docker_terminal_args=(-it)
  else
    echo "stdin이 TTY가 아니어서 rosbag 키보드 제어는 비활성화됩니다." >&2
  fi
  container_name="pvsg_rosbag_input"
  existing_container="$(docker ps -aq --filter "name=^/${container_name}$")"
  if [[ -n "$existing_container" ]]; then
    if [[ -n "$(docker ps -q --filter "name=^/${container_name}$")" ]]; then
      echo "rosbag 입력이 이미 실행 중입니다: $container_name" >&2
      echo "종료: ./scripts/stop_rosbag_input.sh --profile $PVSG_PROFILE" >&2
      exit 1
    fi
    docker rm "$existing_container" >/dev/null
  fi
  exec docker run --rm "${docker_terminal_args[@]}" --init --network host --name "$container_name" \
    -e ROS_DOMAIN_ID="${PVSG_ROS_DOMAIN_ID:-91}" \
    -v "$bag_dir:$bag_dir:ro" "${PVSG_ROS_IMAGE:-eva-humble:local}" bash -lc "$play_command"
fi

pvsg_source_ros
state_dir="${PVSG_SERVICE_STATE_DIR:-$package_dir/outputs/services}"
pid_file="$state_dir/rosbag.pid"
mkdir -p "$state_dir"
if [[ -f "$pid_file" ]] && kill -0 "$(<"$pid_file")" 2>/dev/null; then
  echo "rosbag 입력이 이미 실행 중입니다: PID $(<"$pid_file")" >&2
  echo "종료: ./scripts/stop_rosbag_input.sh --profile $PVSG_PROFILE" >&2
  exit 1
fi
record_bag_context
bash -lc "$play_command" & bag_pid=$!
printf '%s\n' "$bag_pid" >"$pid_file"
cleanup() {
  kill "$bag_pid" 2>/dev/null || true
  wait "$bag_pid" 2>/dev/null || true
  rm -f "$pid_file"
}
trap cleanup EXIT INT TERM
wait "$bag_pid"
