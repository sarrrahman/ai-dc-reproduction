#!/usr/bin/env bash
# WSL2 only.  bash src/hw/serve_vllm.sh [fp8|awq]
set -euo pipefail
case "${1:-fp8}" in
  fp8) MODEL="RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic" ;;
  awq) MODEL="Qwen/Qwen2.5-7B-Instruct-AWQ" ;;
  *) echo "usage: $0 [fp8|awq]"; exit 1 ;;
esac
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.88
