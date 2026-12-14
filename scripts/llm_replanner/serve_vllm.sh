#!/usr/bin/env bash
# Serve the LLM replanner model with vLLM (OpenAI-compatible API).
#   scripts/llm_replanner/serve_vllm.sh MODEL_PATH SERVED_NAME PORT GPU_LIST [TENSOR_PARALLEL]
#   e.g. scripts/llm_replanner/serve_vllm.sh model_weights/Qwen3.5-27B qwen3.5-27b 28101 0
# Then: scripts/llm_replanner/plan_on_run.py --llm-url http://127.0.0.1:PORT/v1/chat/completions --llm-model SERVED_NAME
set -euo pipefail
model_path=$1; served_name=$2; port=$3; gpus=$4; tp=${5:-1}
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
default_vllm="$package_dir/runtime/envs/llm/bin/vllm"  # package list: runtime/environments/llm.*
[[ -x "$default_vllm" ]] || default_vllm=vllm
export CUDA_VISIBLE_DEVICES="$gpus"
# The reported runs used vLLM's PyTorch sampler (same sampling distribution as FlashInfer).
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
exec "${VLLM_BIN:-$default_vllm}" serve "$model_path" \
  --served-model-name "$served_name" \
  --host 127.0.0.1 --port "$port" \
  --tensor-parallel-size "$tp" \
  --max-model-len "${LLM_REPLANNER_MAX_LEN:-32768}" \
  --gpu-memory-utilization "${LLM_REPLANNER_GPU_UTIL:-0.90}" \
  --max-num-seqs "${LLM_REPLANNER_MAX_SEQS:-64}" \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --gdn-prefill-backend triton \
  --reasoning-parser qwen3
