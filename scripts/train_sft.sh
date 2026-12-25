#!/usr/bin/env bash
# Accumulate one epoch of SFT in batches of 16 query records per optimizer update.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
: "${MODEL:?Set MODEL to Qwen3.5-4B}"
: "${TRAIN_DATA:?Set TRAIN_DATA to the No rationale training JSONL}"
: "${VAL_DATA:?Set VAL_DATA to the matching validation JSONL}"
: "${OUTPUT_DIR:?Choose a new directory for this run}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
IFS=, read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
export NPROC_PER_NODE=${#devices[@]}
(( 16 % NPROC_PER_NODE == 0 )) || { echo 'GPU count must divide 16.' >&2; exit 2; }
accum=$((16 / NPROC_PER_NODE))
export IMAGE_MAX_TOKEN_NUM=980 MAX_PIXELS=1003520 QWENVL_BBOX_FORMAT=new
command=(swift sft
  --model "$MODEL"
  --dataset "$TRAIN_DATA"
  --val_dataset "$VAL_DATA"
  --split_dataset_ratio 0
  --dataset_shuffle true
  --train_dataloader_shuffle true
  --load_from_cache_file true
  --group_by_length false
  --seed 42
  --data_seed 42
  --num_train_epochs 1
  --add_non_thinking_prefix true
  --loss_scale default
  --disable_ignore_empty_think true
  --template eomentor_qwen3_5_onprefix_trajectory
  --external_plugins "$ROOT/eomentor/sft/template_plugin.py"
  --preserve_thinking true
  --remove_unused_columns false
  --tuner_type lora
  --torch_dtype bfloat16
  --per_device_train_batch_size 1
  --per_device_eval_batch_size 1
  --gradient_accumulation_steps "$accum"
  --learning_rate 1e-4
  --lora_rank 16
  --lora_alpha 32
  --lora_dropout 0.05
  --target_modules all-linear
  --freeze_vit true
  --freeze_aligner true
  --gradient_checkpointing true
  --vit_gradient_checkpointing false
  --attn_impl flash_attention_2
  --max_length 4096
  --warmup_ratio 0.05
  --optim adamw_torch
  --lr_scheduler_type linear
  --weight_decay 0.1
  --adam_beta1 0.9
  --adam_beta2 0.95
  --adam_epsilon 1e-8
  --max_grad_norm 1.0
  --logging_steps 5
  --logging_first_step true
  --dataset_num_proc 4
  --dataloader_num_workers 4
  --dataloader_pin_memory true
  --report_to none
  --eval_strategy steps
  --eval_steps 500
  --save_strategy epoch
  --save_total_limit 1
  --save_only_model false
  --average_tokens_across_devices true
  --packing false
  --padding_free true
  --output_dir "$OUTPUT_DIR"
  --add_version false
  --ddp_find_unused_parameters false
)
case "${1:---dry-run}" in
  --dry-run) printf '%q ' "${command[@]}"; printf '\n' ;;
  --execute) exec "${command[@]}" ;;
  *) echo 'Use --dry-run or --execute.' >&2; exit 2 ;;
esac
