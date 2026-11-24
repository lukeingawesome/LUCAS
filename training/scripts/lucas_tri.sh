#!/usr/bin/env bash
# LUCAS-Tri with the paper settings: global batch 240 (5 GPUs x 48), 20 epochs, report length 384.
# Set PAIRS, EMB, CT_TYPES, VISION, TEXT, OUT (and EXCLUDE if used). SEED defaults to 42.
set -euo pipefail
cd "$(dirname "$0")/.."
GPUS=${GPUS:-0,1,2,3,4}; N=$(( $(tr -cd , <<<"$GPUS" | wc -c) + 1 ))
RESUME=(); [ -f "$OUT/last.pt" ] && RESUME=(--resume "$OUT/last.pt")
CUDA_VISIBLE_DEVICES=$GPUS torchrun --standalone --nproc_per_node=$N train_ct.py \
  --pairs "$PAIRS" --embeddings "$EMB" --ct-types "$CT_TYPES" --exclude "${EXCLUDE:-}" \
  --vision "$VISION" --text "$TEXT" --text-weight 1 --max-length 384 --output "$OUT" \
  --batch-size $((240 / N)) --sub-batch ${SUB_BATCH:-24} --epochs 20 --seed ${SEED:-42} "${RESUME[@]}"
