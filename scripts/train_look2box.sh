#!/usr/bin/env bash
# Launch one Look2Box training round (4xA100, global batch 48, r=64/a=128, unfrozen LLM+ViT+Aligner).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
: "${MODEL:?Set MODEL to the merged parent checkpoint (Stage-1 SFT for Round 1, merged Round-1 for Round 2)}"
: "${DATA_FILE:?Set DATA_FILE to the routed single-decision Look2Box JSONL for this round}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a fresh output directory}"

ROUND=${ROUND:-1}
GPUS=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
GLOBAL_BATCH=${GLOBAL_BATCH:-48}
LORA_RANK=${LORA_RANK:-64}
LORA_ALPHA=${LORA_ALPHA:-128}
KL_DIR=${KL_DIR:-jsd}
HUBER_BETA=${HUBER_BETA:-0.02}
MASTER_PORT=${MASTER_PORT:-29720}
REPORT_TO=${REPORT_TO:-none}

case "${1:---dry-run}" in
  --dry-run) MODE_FLAG="" ;;
  --execute) MODE_FLAG="--execute" ;;
  *) echo "Use --dry-run or --execute." >&2; exit 2 ;;
esac

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
ARGS=(
  -m eomentor.look2box.runner
  --round "$ROUND"
  --parent "$MODEL"
  --dataset "$DATA_FILE"
  --output-dir "$OUTPUT_DIR"
  --gpus "$GPUS"
  --global-batch "$GLOBAL_BATCH"
  --lora-rank "$LORA_RANK"
  --lora-alpha "$LORA_ALPHA"
  --kl-dir "$KL_DIR"
  --huber-beta "$HUBER_BETA"
  --master-port "$MASTER_PORT"
  --report-to "$REPORT_TO"
)
PYTHON=${PYTHON:-$(command -v python || command -v python3)}
[[ -z "$MODE_FLAG" ]] || ARGS+=("$MODE_FLAG")
exec "$PYTHON" "${ARGS[@]}"
