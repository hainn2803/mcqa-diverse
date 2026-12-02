#!/bin/sh
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
PYTHON=${PYTHON:-python}
SEED=${SEED:-0}
DATASET=${DATASET:-data_relative_3objects_v4_full_balanced_seed${SEED}}
SDAS=${SDAS:-results_relative_3objects_v4_full_balanced_sdas_seed${SEED}}
SDAS_IF=${SDAS_IF:-results_relative_3objects_v4_full_balanced_if_seed${SEED}}
OUTPUT=${OUTPUT:-results_relative_3objects_grid_seed${SEED}}
exec "$PYTHON" mcqa_relative_grid_3objects.py \
    --dataset "$DATASET" --sdas-root "$SDAS" --sdas-if-root "$SDAS_IF" \
    --output "$OUTPUT" --seed "$SEED" "$@"
