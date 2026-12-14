#!/usr/bin/env bash
set -euo pipefail

# Usage: run_live_foundation_models.sh [scene-config.json] [server options...]
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
package_dir="$(cd -- "$script_dir/../.." && pwd)"
scene_config="${1:-${PVSG_SCENE_CONFIG:-$package_dir/configs/scenes/eval2_t08.json}}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ ! -f "$scene_config" ]]; then
  echo "scene config not found: $scene_config" >&2
  exit 2
fi
model_root="${PVSG_MODEL_ROOT:-$package_dir/model_weights}"
perception_python="${PVSG_PERCEPTION_PYTHON:-${package_dir}/runtime/envs/perception/bin/python}"
if [[ ! -x "$perception_python" ]]; then
  echo "foundation-model Python not found or not executable: $perception_python" >&2
  echo "Set PVSG_PERCEPTION_PYTHON in the selected runtime profile." >&2
  exit 2
fi
detector_config="${PVSG_DETECTOR_CONFIG:-$package_dir/configs/perception/detection.yaml}"
dino_appearance_config="${PVSG_DINO_APPEARANCE_CONFIG:-$package_dir/configs/perception/dinov3_appearance.yaml}"
foreground_occlusion_config="${PVSG_FOREGROUND_OCCLUSION_CONFIG:-$package_dir/configs/perception/foreground_occlusion.yaml}"
mobile_sam_weights="${PVSG_MOBILE_SAM_WEIGHTS:-$model_root/ultralytics/mobile_sam.pt}"
if [[ ! -f "$detector_config" ]]; then
  echo "detector config not found: $detector_config" >&2
  exit 2
fi
if [[ ! -f "$dino_appearance_config" ]]; then
  echo "DINO appearance config not found: $dino_appearance_config" >&2
  exit 2
fi
if [[ ! -f "$foreground_occlusion_config" ]]; then
  echo "foreground occlusion config not found: $foreground_occlusion_config" >&2
  exit 2
fi
person_segmentation_weights="${PVSG_PERSON_SEGMENTATION_WEIGHTS:-$model_root/ultralytics/yolo26n-seg.pt}"
if [[ ! -f "$person_segmentation_weights" ]]; then
  echo "YOLO person segmentation weight not found: $person_segmentation_weights" >&2
  exit 2
fi
mapfile -t classes < <("$perception_python" - "$scene_config" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
if int(payload.get("schema_version", -1)) == 2:
    rows = [
        *payload.get("structures", []),
        *payload.get("movable_classes", []),
        *payload.get("excluded_classes", []),
    ]
else:
    rows = payload.get("objects", [])
for row in rows:
    label = str(row.get("label", "")).strip()
    if label:
        print(label)
# These two labels are used only during the mapper's startup calibration.
# They are kept in the resident detector vocabulary even when a scene file
# deliberately omits structural nodes such as sink/countertop.
print("countertop")
print("silver sink")
PY
)
if [[ ${#classes[@]} -eq 0 ]]; then
  echo "scene config has no detection labels: $scene_config" >&2
  exit 2
fi
export PYTHONPATH="$package_dir/src${PYTHONPATH:+:$PYTHONPATH}"
default_dinov3_checkpoint="$package_dir/model_weights/dinov3/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"

exec "$perception_python" -m probabilistic_voxel_sg.perception.online.server \
  --grounding-dino-repo "$model_root/groundingdino/GroundingDINO" \
  --grounding-dino-config "$model_root/groundingdino/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py" \
  --grounding-dino-checkpoint "${PVSG_GROUNDING_DINO_CHECKPOINT:-$model_root/groundingdino/groundingdino_swint_ogc.pth}" \
  --grounding-dino-text-encoder "$model_root/groundingdino/bert-base-uncased" \
  --mobile-sam-weights "$mobile_sam_weights" \
  --dinov3-checkpoint "${PVSG_DINOV3_CHECKPOINT:-$default_dinov3_checkpoint}" \
  --detector-config "$detector_config" \
  --dino-appearance-config "$dino_appearance_config" \
  --foreground-occlusion-config "$foreground_occlusion_config" \
  --person-segmentation-weights "$person_segmentation_weights" \
  --person-segmentation-device "${PVSG_PERSON_SEGMENTATION_DEVICE:-0}" \
  --masa-host "${PVSG_MASA_HOST:-127.0.0.1}" \
  --masa-port "${PVSG_MASA_PORT:-15992}" \
  --port "${PVSG_PERCEPTION_PORT:-15991}" \
  --classes "${classes[@]}" \
  "$@"
