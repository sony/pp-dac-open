#!/usr/bin/env bash
set -euo pipefail

# Default (overlap-save):
#   bash jobs/inference/reconstruct_chunkwise.sh [RUN_NAME] [DATASET_ROOT] [MANIFEST_PATH] [OUTPUT_DIR]
# Overlap-add:
#   STRATEGY=overlap-add bash jobs/inference/reconstruct_chunkwise.sh

RUN_NAME="${1:-pp_dac_stage2_long_context}"
RUN_DIR="runs/$RUN_NAME"
DATASET_ROOT_OVERRIDE="${2:-${DATASET_ROOT_OVERRIDE:-data/test}}"
MANIFEST_PATH="${3:-${MANIFEST_PATH:-configs/data/manifests/test.txt}}"
OUTPUT_DIR="${4:-${OUTPUT_DIR:-outputs/$RUN_NAME}}"

STRATEGY="${STRATEGY:-overlap-save}"
DEVICE="${DEVICE:-auto}"
INFERENCE_DTYPE="${INFERENCE_DTYPE:-bfloat16}"
CHUNK_BATCH_SIZE="${CHUNK_BATCH_SIZE:-1}"
BOUNDARY_PAD_MODE="${BOUNDARY_PAD_MODE:-constant}"

EXTRA_ARGS=()
if [[ -n "$DATASET_ROOT_OVERRIDE" ]]; then
  EXTRA_ARGS+=(--dataset-root "$DATASET_ROOT_OVERRIDE")
fi

STRATEGY_ARGS=()
case "$STRATEGY" in
  overlap-save)
    STRATEGY_ARGS+=(
      --core-num-samples "${CORE_NUM_SAMPLES:-480000}"
      --left-context-num-samples "${LEFT_CONTEXT_NUM_SAMPLES:-48000}"
      --right-context-num-samples "${RIGHT_CONTEXT_NUM_SAMPLES:-47996}"
    )
    ;;
  overlap-add)
    STRATEGY_ARGS+=(
      --window-num-samples "${WINDOW_NUM_SAMPLES:-959996}"
      --overlap-num-samples "${OVERLAP_NUM_SAMPLES:-47996}"
      --window-type "${WINDOW_TYPE:-hann}"
      --window-beta "${WINDOW_BETA:-14.0}"
    )
    ;;
  *)
    echo "Unsupported STRATEGY '$STRATEGY'; expected overlap-save or overlap-add." >&2
    exit 2
    ;;
esac

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python \
  scripts/infer_manifest_reconstruct_chunkwise.py \
  --resolved-config "$RUN_DIR/resolved_config.json" \
  --checkpoint-path "$RUN_DIR/checkpoints/latest.ckpt" \
  --manifest-path "$MANIFEST_PATH" \
  --output-dir "$OUTPUT_DIR/$STRATEGY" \
  --append-ckpt-step-subdir \
  --device "$DEVICE" \
  --inference-dtype "$INFERENCE_DTYPE" \
  --strategy "$STRATEGY" \
  --chunk-batch-size "$CHUNK_BATCH_SIZE" \
  --boundary-pad-mode "$BOUNDARY_PAD_MODE" \
  --output-format flac \
  --skip-existing \
  "${STRATEGY_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"