#!/usr/bin/env bash
# Serve one of the pipeline's models with vLLM (OpenAI-compatible API).
#
#   GPU=0 PORT=18120 bash serving/serve_vllm.sh judge       # Qwen3.6-35B-A3B FP8, tool calling
#   GPU=1 PORT=18098 bash serving/serve_vllm.sh gptoss      # gpt-oss-20b, chain s2
#   GPU=2 PORT=18081 bash serving/serve_vllm.sh generator   # the Layer-2 RL generator, pinned revision
#
# The model is downloaded into the Hugging Face cache on first start (HF_HOME
# moves the cache). Each model is served under the name configs/reccon.yaml
# gives it, so the pipeline's sampling recipe (reccon/sampling.py) applies.
#
# Environment: GPU, PORT, HOST (127.0.0.1), MAX_LEN (context window; judge up to 262144, gptoss up to 131072), GPU_MEM_UTIL (the preset's share of
# the GPU; lower it to put two servers on one GPU), MAX_NUM_SEQS, VLLM_PY (a
# python with vLLM, default python), EXTRA_ARGS (more vLLM flags). vLLM builds
# kernels on first start and needs ninja and, with CUDA_HOME set, nvcc.
set -euo pipefail
ROLE=${1:?usage: serve_vllm.sh judge|gptoss|generator}
VLLM_PY=${VLLM_PY:-python}
export PATH="$(dirname "$(command -v "$VLLM_PY")"):${CUDA_HOME:+$CUDA_HOME/bin:}$PATH"
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU}
export TOKENIZERS_PARALLELISM=false

case "$ROLE" in
  judge)
    MODEL=Qwen/Qwen3.6-35B-A3B-FP8; NAME=qwen/qwen3.6-35b-a3b; REV=main
    LEN=65536; UTIL=0.92; TOOL=qwen3_coder; REASON=qwen3
    ROLE_ARGS=(--enable-prefix-caching --limit-mm-per-prompt '{"image": 0, "video": 0}') ;;
  gptoss)
    MODEL=openai/gpt-oss-20b; NAME=openai/gpt-oss-20b; REV=main
    LEN=65536; UTIL=0.85; TOOL=openai; REASON=openai_gptoss
    ROLE_ARGS=(--enable-prefix-caching) ;;
  generator)
    MODEL=RyanFoxW/btprop-rl-w26-qwen3-8b; NAME=RyanFoxW/btprop-rl-w26-qwen3-8b
    REV=ef25aa40b0d461e1ca9ae07afa4b032e5abb1b4f
    LEN=32768; UTIL=0.85; TOOL=hermes; REASON=qwen3
    ROLE_ARGS=() ;;
  *) echo "unknown model role: $ROLE (judge, gptoss or generator)"; exit 1 ;;
esac

exec "$VLLM_PY" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --revision "$REV" --served-model-name "$NAME" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:?set PORT}" \
  --max-model-len "${MAX_LEN:-$LEN}" --gpu-memory-utilization "${GPU_MEM_UTIL:-$UTIL}" \
  --max-num-seqs "${MAX_NUM_SEQS:-48}" "${ROLE_ARGS[@]}" \
  --enable-auto-tool-choice --tool-call-parser "$TOOL" --reasoning-parser "$REASON" \
  ${EXTRA_ARGS:-}
