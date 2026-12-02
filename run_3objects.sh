#!/bin/sh
set -eu

export CUDA_VISIBLE_DEVICES=0

DATASET=data_relative_4objects_v3_balanced_seed0
SDAS=results_relative_4objects_v3_balanced_sdas_seed0
SDAS_IF=results_relative_4objects_v3_balanced_if_seed0
GDAS=results_relative_4objects_v3_balanced_gdas_222222_seed0
CONFIG=if_config_4objects.json

run() {
    VAR=$1
    shift

    python mcqa_relative_sdas.py \
        --dataset "$DATASET" \
        --output "$SDAS" \
        --variables "$VAR" \
        --layers "$@" \
        --seed 0 \
        --dim 128 \
        --epochs 20 \
        --lr 0.01 \
        --train-batch-size 8 \
        --eval-batch-size 16
}

# 1. SDAS candidate layers
run Q $(seq 6 10)
run AT $(seq 22 31)
run AP $(seq 8 14)

for VAR in O1_swap O2_swap O3_swap O4_swap; do
    run "$VAR" $(seq 0 4)
done

# 2. Fixed configuration
cat > "$CONFIG" <<'EOF'
{
    "O1_swap": 2,
    "O2_swap": 2,
    "O3_swap": 2,
    "O4_swap": 2,
    "Q": 8,
    "AP": 11,
    "AT": 26
}
EOF

# 3. SDAS IF evaluation
python mcqa_relative_if.py \
    --dataset "$DATASET" \
    --sdas-root "$SDAS" \
    --output "$SDAS_IF" \
    --config "$CONFIG" \
    --seed 0 \
    --batch-size 16

# 4. GDAS training + IF evaluation
python mcqa_relative_gdas.py \
    --dataset "$DATASET" \
    --sdas-root "$SDAS" \
    --sdas-if-root "$SDAS_IF" \
    --output "$GDAS" \
    --config "$CONFIG" \
    --weights 222222 \
    --batch-size 16