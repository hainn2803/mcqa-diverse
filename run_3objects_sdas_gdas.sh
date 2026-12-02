#!/bin/sh
set -eu

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
PYTHON=${PYTHON:-python}
DATASET=${DATASET:-data_relative_3objects_v4_full_balanced_seed0}
SDAS=${SDAS:-results_relative_3objects_v4_full_balanced_sdas_seed0}
SDAS_IF=${SDAS_IF:-results_relative_3objects_v4_full_balanced_if_seed0}
GDAS=${GDAS:-results_relative_3objects_v4_full_balanced_gdas_222222_seed0}
CONFIG=${CONFIG:-if_config_3objects.json}

run() {
    VAR=$1
    shift
    echo "=== SDAS $VAR | layers: $* ==="
    "$PYTHON" mcqa_relative_sdas_3objects.py \
        --dataset "$DATASET" \
        --output "$SDAS" \
        --variables "$VAR" \
        --layers "$@" \
        --seed 0 --dim 128 --epochs 20 --lr 0.01 \
        --train-batch-size 8 --eval-batch-size 16
}

# Generate all six variable banks if not already present.
if [ ! -f "$DATASET/metadata.json" ]; then
    "$PYTHON" mcqa_relative_dataset_3objects.py \
        --output "$DATASET" --seed 0 --split-seed 0 --max-candidates 500000
fi

# Stage 1: candidate layer sweep (Q first).
run Q $(seq 4 12)
run AT $(seq 17 31)
run AP $(seq 7 15)
for VAR in O1_swap O2_swap O3_swap; do
    run "$VAR" $(seq 0 6)
done

# Stage 2: fixed configuration, not a Cartesian product.
cat > "$CONFIG" <<'JSON'
{
    "O1_swap": 2,
    "O2_swap": 2,
    "O3_swap": 2,
    "Q": 8,
    "AP": 11,
    "AT": 26
}
JSON

echo '=== SDAS IF evaluation ==='
"$PYTHON" mcqa_relative_if_3objects.py \
    --dataset "$DATASET" \
    --sdas-root "$SDAS" \
    --output "$SDAS_IF" \
    --config "$CONFIG" \
    --seed 0 --batch-size 16

# The v4 GDAS entry point trains and then evaluates IF itself.
echo '=== GDAS 222222 training + IF evaluation ==='
"$PYTHON" mcqa_relative_gdas_3objects.py \
    --dataset "$DATASET" \
    --sdas-root "$SDAS" \
    --sdas-if-root "$SDAS_IF" \
    --output "$GDAS" \
    --config "$CONFIG" \
    --weights 222222 --batch-size 16

echo "SDAS IF: $SDAS_IF/summary.csv"
echo "GDAS IF: $GDAS/summary.csv"
