#!/usr/bin/env bash
set -euo pipefail

# Run official MASA plug-and-play tracking in its isolated Python 3.11 environment.
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
package_dir="$(cd -- "$script_dir/../.." && pwd)"
masa_python="${PVSG_MASA_PYTHON:-${package_dir}/runtime/envs/masa/bin/python}"
masa_root="${PVSG_MASA_ROOT:-${package_dir}/vendor/masa}"
if [[ ! -x "$masa_python" ]]; then
  echo "MASA Python not found or not executable: $masa_python" >&2
  echo "Set PVSG_MASA_PYTHON in the selected runtime profile." >&2
  exit 2
fi
export PYTHONPATH="$package_dir/src:$masa_root${PYTHONPATH:+:$PYTHONPATH}"
# Do not prepend the conda environment's generic lib directory here. PyTorch
# already resolves its bundled torch/lib dependencies; forcing this directory
# first makes libtorch_python.so bind to an incompatible libtorch symbol set.
exec "$masa_python" -m probabilistic_voxel_sg.perception.online.masa_server \
  --masa-repo "$masa_root" \
  --masa-config "$masa_root/configs/masa-one/masa_r50_plug_and_play.py" \
  --masa-checkpoint "${PVSG_MASA_CHECKPOINT:-$package_dir/model_weights/masa/masa_r50.pth}" \
  --device "${PVSG_MASA_DEVICE:-cuda:0}" \
  --memo-tracklet-frames "${PVSG_MASA_MEMO_FRAMES:-90}" \
  --tracker-fps "${PVSG_MASA_FPS:-5}" \
  --host "${PVSG_MASA_HOST:-127.0.0.1}" \
  --port "${PVSG_MASA_PORT:-15992}" \
  "$@"
