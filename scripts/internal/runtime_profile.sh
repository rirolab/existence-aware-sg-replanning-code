#!/usr/bin/env bash

# Shared runtime/profile helpers. Public launchers source this file.
pvsg_package_dir() {
  cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd
}

pvsg_load_profile() {
  local package_dir profile profile_file
  package_dir="$(pvsg_package_dir)"
  profile="${1:-${PVSG_PROFILE:-}}"
  if [[ -z "$profile" ]]; then
    if [[ -f /opt/ros/humble/setup.bash ]]; then
      profile=workstation
    else
      profile=local
    fi
  fi
  if [[ ! "$profile" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "invalid runtime profile: $profile" >&2
    return 2
  fi
  profile_file="$package_dir/configs/runtime/$profile.env"
  if [[ ! -f "$profile_file" ]]; then
    echo "runtime profile not found: $profile_file" >&2
    echo "available profiles: local, workstation" >&2
    return 2
  fi
  export PVSG_PROJECT_ROOT="$package_dir"
  # shellcheck disable=SC1090
  source "$profile_file"
  local override_file="$package_dir/configs/runtime/$profile.local.env"
  if [[ -f "$override_file" ]]; then
    # shellcheck disable=SC1090
    source "$override_file"
  fi
  export PVSG_PROFILE="$profile"
  export PVSG_MODEL_ROOT="${PVSG_MODEL_ROOT:-$package_dir/model_weights}"
  export PVSG_DINOV3_CHECKPOINT="${PVSG_DINOV3_CHECKPOINT:-$PVSG_MODEL_ROOT/dinov3/dinov3_vits16_pretrain_lvd1689m-08c60483.pth}"
  export PVSG_MASA_ROOT="${PVSG_MASA_ROOT:-$package_dir/vendor/masa}"
  export FAST_DOWNWARD_PATH="${FAST_DOWNWARD_PATH:-$package_dir/vendor/fast-downward/fast-downward.py}"
  export HF_HOME="${HF_HOME:-$package_dir/runtime/cache/huggingface}"
  export TORCH_HOME="${TORCH_HOME:-$package_dir/runtime/cache/torch}"
  pvsg_resolve_conda_python PVSG_PERCEPTION_PYTHON e-videoagent
  pvsg_resolve_conda_python PVSG_MASA_PYTHON masaenv
  case "${PVSG_ROS_RUNTIME:-}" in
    host|docker) ;;
    *) echo "PVSG_ROS_RUNTIME must be 'host' or 'docker'" >&2; return 2 ;;
  esac
}

pvsg_resolve_conda_python() {
  local variable_name="$1" environment_name="$2" current candidate root env_path
  current="${!variable_name:-}"
  [[ -z "$current" ]] || return 0
  local project_environment
  case "$variable_name" in
    PVSG_PERCEPTION_PYTHON) project_environment=perception ;;
    PVSG_MASA_PYTHON) project_environment=masa ;;
    *) project_environment="$environment_name" ;;
  esac
  candidate="$(pvsg_package_dir)/runtime/envs/$project_environment/bin/python"
  if [[ -x "$candidate" ]]; then
    printf -v "$variable_name" "%s" "$candidate"
    export "$variable_name"
    return 0
  fi
  # Leave a predictable missing project path for the caller's readiness check;
  # do not silently select another globally installed environment.
  printf -v "$variable_name" '%s' "$candidate"
  export "$variable_name"

}

pvsg_load_profile_arg() {
  if [[ "${1:-}" == --profile ]]; then
    [[ -n "${2:-}" ]] || { echo "--profile requires a name" >&2; return 2; }
    pvsg_load_profile "$2"
    PVSG_PROFILE_ARG_COUNT=2
  else
    pvsg_load_profile
    PVSG_PROFILE_ARG_COUNT=0
  fi
}

pvsg_load_input_config() {
  local package_dir input_name input_file
  package_dir="$(pvsg_package_dir)"
  input_name="${1:-${PVSG_INPUT_CONFIG:-live_oak_rectified}}"
  if [[ ! "$input_name" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "invalid input config: $input_name" >&2
    return 2
  fi
  input_file="$package_dir/configs/input/$input_name.env"
  if [[ ! -f "$input_file" ]]; then
    echo "input config not found: $input_file" >&2
    echo "available input configs:" >&2
    find "$package_dir/configs/input" -maxdepth 1 -type f -name '*.env' \
      -printf '  %f\\n' 2>/dev/null | sed 's/\\.env$//' >&2
    return 2
  fi
  # shellcheck disable=SC1090
  source "$input_file"
  export PVSG_INPUT_CONFIG="$input_name"
}

pvsg_source_ros() {
  local ros_setup="${PVSG_ROS_SETUP:-/opt/ros/${PVSG_ROS_DISTRO:-humble}/setup.bash}"
  if [[ ! -f "$ros_setup" ]]; then
    echo "ROS 2 setup not found: $ros_setup" >&2
    echo "Select the Docker profile or set PVSG_ROS_SETUP." >&2
    return 1
  fi
  set +u
  # shellcheck disable=SC1090
  source "$ros_setup"
  set -u
  export ROS_DOMAIN_ID="${PVSG_ROS_DOMAIN_ID:-91}"
}

pvsg_require_docker() {
  command -v docker >/dev/null || { echo "docker command not found" >&2; return 1; }
  docker image inspect "${PVSG_ROS_IMAGE:-eva-humble:local}" >/dev/null 2>&1 || {
    echo "Docker image not found: ${PVSG_ROS_IMAGE:-eva-humble:local}" >&2
    return 1
  }
}
