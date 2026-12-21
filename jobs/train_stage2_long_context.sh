#!/usr/bin/env bash
set -euo pipefail

STAGE1_CKPT="${1:-runs/pp_dac_stage1_pretrain/checkpoints/latest.ckpt}"
if [[ $# -gt 0 ]]; then
  shift
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python scripts/train.py \
  --config configs/train/pp_dac_stage2_long_context.yaml \
  --ckpt-path "$STAGE1_CKPT" "$@"