#!/usr/bin/env bash
# LUCAS-Report with the paper settings: global batch 240 (5 GPUs x 48), 20 epochs, report length 384.
# Set PAIRS, VISION, TEXT, OUT (and EXCLUDE if used). SEED defaults to 42.
set -euo pipefail
cd "$(dirname "$0")/.."
GPUS=${GPUS:-0,1,2,3,4}; N=$(( $(tr -cd , <<<"$GPUS" | wc -c) + 1 ))
RESUME=(); [ -f "$OUT/last.pt" ] && RESUME=(--resume "$OUT/last.pt")
CUDA_VISIBLE_DEVICES=$GPUS torchrun --standalone --nproc_per_node=$N train_report.py \
  --pairs "$PAIRS" --vision "$VISION" --text "$TEXT" --exclude "${EXCLUDE:-}" --output "$OUT" \
  --batch-size $((240 / N)) --epochs 20 --max-length 384 --seed ${SEED:-42} "${RESUME[@]}"
