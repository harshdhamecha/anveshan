#!/usr/bin/env bash
# ~/serving/serve.sh — usage: ./serve.sh vl4b | vl8b | vl8b-agent | vl8b-text | qwen35-text | gemma4-text | gemma4-agent | planner | reranker | reranker-small | gpt-oss-agent
source ~/serving/.venv/bin/activate
export CUDA_HOME=/usr/local/cuda-13.2
[ -x "$CUDA_HOME/bin/nvcc" ] || { echo "CUDA 13.2 toolkit missing at $CUDA_HOME"; exit 1; }
export PATH=$CUDA_HOME/bin:$PATH

COMMON="--gpu-memory-utilization 0.92 --max-num-seqs 16 --allowed-local-media-path /home/harsh"

case "$1" in
  vl4b)    vllm serve Qwen/Qwen3-VL-4B-Instruct $COMMON --max-model-len 12288 \
             --limit-mm-per-prompt.image 0 --limit-mm-per-prompt.video 1 ;;
  vl8b)    vllm serve Qwen/Qwen3-VL-8B-Instruct-FP8 $COMMON --max-model-len 8192 \
             --limit-mm-per-prompt.image 0 --limit-mm-per-prompt.video 1 ;;
  planner) vllm serve Qwen/Qwen3-8B-AWQ $COMMON --max-model-len 16384 ;;
  vl8b-agent) vllm serve Qwen/Qwen3-VL-8B-Instruct-FP8 $COMMON --max-model-len 16384 \
               --limit-mm-per-prompt.image 0 --limit-mm-per-prompt.video 1 \
               --enable-auto-tool-choice --tool-call-parser hermes --max-num-seqs 4 ;;
  # RAG planner (Stage 7a): text only. It doesn't fit beside the reranker on 16 GB: use the harness's --captions-from.
  vl8b-text) vllm serve Qwen/Qwen3-VL-8B-Instruct-FP8 $COMMON --max-model-len 8192 --language-model-only ;;
  # Other local RAG planners (Stage 7a), text only. gpt-oss-20b doesn't fit on 16 GB (tested 2026-12-27).
  qwen35-text) vllm serve RedHatAI/Qwen3.5-9B-FP8-dynamic $COMMON --max-model-len 8192 --language-model-only ;;
  gemma4-text) vllm serve google/gemma-4-12B-it-qat-w4a16-ct $COMMON --max-model-len 8192 --language-model-only ;;
  # Gemma as the agent's planner: tool calling. Sized to leave room for `reranker-small`; start this one first.
  # The cache size of both is fixed: worked out from the free memory, it came out too large when something else was on the GPU.
  gemma4-agent) vllm serve google/gemma-4-12B-it-qat-w4a16-ct $COMMON --max-model-len 12288 --language-model-only \
                 --gpu-memory-utilization 0.79 --kv-cache-memory 2600000000 --max-num-batched-tokens 2048 \
                 --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 --max-num-seqs 4 ;;
  # Search reranker (decision 0015) on :8002. Small model: 0.25 of the GPU leaves room for a Qwen-VL model.
  reranker) vllm serve Qwen/Qwen3-Reranker-0.6B --runner pooling --port 8002 --max-model-len 1024 \
              --gpu-memory-utilization 0.25 \
              --hf-overrides '{"architectures":["Qwen3ForSequenceClassification"],"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}' ;;
  # The same model in less memory, beside gemma4-agent.
  reranker-small) vllm serve Qwen/Qwen3-Reranker-0.6B --runner pooling --port 8002 --max-model-len 1024 \
              --gpu-memory-utilization 0.17 --kv-cache-memory 800000000 --max-num-seqs 16 --max-num-batched-tokens 2048 \
              --hf-overrides '{"architectures":["Qwen3ForSequenceClassification"],"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}' ;;
  # gpt-oss-20b as the agent's planner, with llama.cpp instead of vLLM (which runs out of memory). Its own 4-bit weights.
  # -c is shared by the -np slots. More layers on the CPU, if it doesn't fit beside `reranker-small`: --n-cpu-moe N.
  gpt-oss-agent) L=~/serving/llama.cpp-b13816; BIN=$(dirname "$(find $L -name llama-server | head -1)")
             export LD_LIBRARY_PATH=$BIN:$(dirname "$(find $L -name 'libcudart.so*' | head -1)")
             "$BIN/llama-server" -hf ggml-org/gpt-oss-20b-GGUF --offline --alias gpt-oss-20b --port 8000 --jinja \
               -ngl 99 --fit off -np 2 -c 32768 --n-cpu-moe "${N_CPU_MOE:-0}" ;;
  *) echo "usage: $0 vl4b|vl8b|vl8b-agent|vl8b-text|qwen35-text|gemma4-text|gemma4-agent|planner|reranker|reranker-small|gpt-oss-agent"; exit 1 ;;
esac
