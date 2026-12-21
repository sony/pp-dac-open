#!/usr/bin/env bash
set -euo pipefail

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python scripts/train.py \
  --config configs/train/pp_dac_stage1_pretrain.yaml "$@"