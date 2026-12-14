#!/usr/bin/env bash
set -uo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
package_dir="$(cd -- "$script_dir/.." && pwd)"
# shellcheck source=internal/runtime_profile.sh
source "$script_dir/internal/runtime_profile.sh"
pvsg_load_profile_arg "$@" || exit $?
shift "$PVSG_PROFILE_ARG_COUNT"
[[ $# -eq 0 ]] || { echo "usage: $0 [--profile local|workstation]" >&2; exit 2; }

failures=0
ok() { printf 'OK   %s\n' "$1"; }
bad() { printf 'FAIL %s\n' "$1"; failures=$((failures + 1)); }
check_file() { [[ -f "$2" ]] && ok "$1: $2" || bad "$1: $2"; }
check_optional() { [[ -f "$2" ]] && ok "$1: $2" || printf 'SKIP %s (optional): %s\n' "$1" "$2"; }

echo "profile: $PVSG_PROFILE (ROS runtime: $PVSG_ROS_RUNTIME)"
if [[ "$PVSG_ROS_RUNTIME" == docker ]]; then
  command -v docker >/dev/null && ok 'docker command' || bad 'docker command'
  docker image inspect "${PVSG_ROS_IMAGE:-eva-humble:local}" >/dev/null 2>&1 \
    && ok "ROS image: ${PVSG_ROS_IMAGE:-eva-humble:local}" \
    || bad "ROS image: ${PVSG_ROS_IMAGE:-eva-humble:local}"
else
  ros_setup="${PVSG_ROS_SETUP:-/opt/ros/${PVSG_ROS_DISTRO:-humble}/setup.bash}"
  ros_python="${PVSG_ROS_PYTHON:-python3}"
  check_file 'ROS setup' "$ros_setup"
  if [[ -f "$ros_setup" ]] && [[ -x "$ros_python" ]]; then
    if bash -c 'set +u; source "$1"; set -u; export PYTHONPATH="$2/src:${PYTHONPATH:-}"; "$3" -c "import cv2, message_filters, numpy, rclpy, yaml; import probabilistic_voxel_sg.runtime.node"' \
      bash "$ros_setup" "$package_dir" "$ros_python" 2>/dev/null; then
      ok "ROS mapper Python imports: $ros_python"
    else
      bad "ROS mapper Python imports: $ros_python"
    fi
  else
    bad "ROS Python executable: $ros_python"
  fi
fi

model_root="${PVSG_MODEL_ROOT:-$package_dir/model_weights}"
default_dinov3_checkpoint="$package_dir/model_weights/dinov3/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
perception_python="${PVSG_PERCEPTION_PYTHON:-${package_dir}/runtime/envs/perception/bin/python}"
check_file 'foundation Python' "$perception_python"
if [[ -x "$perception_python" ]]; then
  if "$perception_python" -c 'import timm; assert "vit_small_patch16_dinov3_qkvb" in timm.list_models("*dinov3*")' 2>/dev/null; then
    ok 'timm DINOv3 model registration'
  else
    bad 'timm DINOv3 model registration (install timm>=1.0.28)'
  fi
fi
check_file 'MASA Python' "${PVSG_MASA_PYTHON:-${package_dir}/runtime/envs/masa/bin/python}"
check_file 'MASA config' "${PVSG_MASA_ROOT:-${package_dir}/vendor/masa}/configs/masa-one/masa_r50_plug_and_play.py"
check_file 'MASA checkpoint' "${PVSG_MASA_CHECKPOINT:-$package_dir/model_weights/masa/masa_r50.pth}"
check_file 'GroundingDINO checkpoint' "${PVSG_GROUNDING_DINO_CHECKPOINT:-$model_root/groundingdino/groundingdino_swint_ogc.pth}"
mobile_sam_weights="${PVSG_MOBILE_SAM_WEIGHTS:-$model_root/ultralytics/mobile_sam.pt}"
if [[ -z "${PVSG_MOBILE_SAM_WEIGHTS:-}" && ! -f "$mobile_sam_weights" ]]; then
  mobile_sam_weights="$model_root/ultralytics/mobile_sam.pt"
fi
check_file 'MobileSAM checkpoint' "$mobile_sam_weights"
check_file 'DINOv3 checkpoint' "${PVSG_DINOV3_CHECKPOINT:-$default_dinov3_checkpoint}"
check_file 'GroundingDINO text encoder config' "$model_root/groundingdino/bert-base-uncased/config.json"
check_file 'YOLO person segmentation' "${PVSG_PERSON_SEGMENTATION_WEIGHTS:-$model_root/ultralytics/yolo26n-seg.pt}"
check_optional 'Fast Downward' "${FAST_DOWNWARD_PATH:-$package_dir/vendor/fast-downward/fast-downward.py}"

if (( failures > 0 )); then
  echo "$failures required item(s) missing. Override their PVSG_* paths in the selected profile or your shell." >&2
  exit 1
fi
echo 'runtime is ready'
