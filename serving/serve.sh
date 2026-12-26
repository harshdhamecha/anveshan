#!/usr/bin/env bash
# ~/serving/serve.sh — usage: ./serve.sh vl4b | vl8b | vl8b-agent | vl8b-text | qwen35-text | gemma4-text | planner | reranker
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
  # Search reranker (decision 0015) on :8002. Small model: 0.25 of the GPU leaves room for a Qwen-VL model.
  reranker) vllm serve Qwen/Qwen3-Reranker-0.6B --runner pooling --port 8002 --max-model-len 1024 \
              --gpu-memory-utilization 0.25 \
              --hf-overrides '{"architectures":["Qwen3ForSequenceClassification"],"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}' ;;
  *) echo "usage: $0 vl4b|vl8b|vl8b-agent|vl8b-text|qwen35-text|gemma4-text|planner|reranker"; exit 1 ;;
esac
