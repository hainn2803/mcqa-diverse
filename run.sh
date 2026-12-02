#!/bin/bash
set -eu

export CUDA_VISIBLE_DEVICES=0

DATASET=data_relative_4objects_v3_seed0
OUTPUT=results_relative_4objects_v3_sdas_seed0

run_sdas() {
    python mcqa_relative_sdas.py \
        --dataset "$DATASET" \
        --output "$OUTPUT" \
        --q-training position_focused \
        --seed 0 \
        --dim 128 \
        --epochs 20 \
        --lr 0.01 \
        --train-batch-size 8 \
        --eval-batch-size 16 \
        "$@"
}

# Q
run_sdas --variables Q --layers $(seq 8 10)

# AT
run_sdas --variables AT --layers $(seq 22 31)

# AP
run_sdas --variables AP --layers $(seq 8 13)

# Object handles
for VAR in O1_swap O2_swap O3_swap O4_swap; do
    run_sdas --variables "$VAR" --layers $(seq 0 6)
done