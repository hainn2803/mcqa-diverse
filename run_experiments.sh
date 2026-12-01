#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python}
SEEDS=${SEEDS:-"0 1 2 3 4"}
METHODS=${METHODS:-"standard 020202 202020 222200 222222"}
STAGE=${STAGE:-train}
ROOT=${ROOT:-runs_two_object_mcqa_diverse}
DATA_PATH=${DATA_PATH:-randomized_two_object_mcqa_diverse}
TRAIN_SIZE=${TRAIN_SIZE:-1000}
CAL_SIZE=${CAL_SIZE:-400}
TEST_SIZE=${TEST_SIZE:-400}
DIM=${DIM:-128}
EPOCHS=${EPOCHS:-20}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-2}
BATCH_SIZE=${BATCH_SIZE:-4}
MAX_CONFIGS=${MAX_CONFIGS:-100}
TEST_MODES=${TEST_MODES:-mixed,sensitive,controlled}
C1_LAYERS=${C1_LAYERS:-auto}
C2_LAYERS=${C2_LAYERS:-auto}
C_CHOSEN_LAYERS=${C_CHOSEN_LAYERS:-auto}
AP_LAYERS=${AP_LAYERS:-auto}
AT_LAYERS=${AT_LAYERS:-auto}
common=(--data-path "$DATA_PATH" --root "$ROOT" --train-size "$TRAIN_SIZE" --cal-size "$CAL_SIZE" --test-size "$TEST_SIZE" --dim "$DIM" --epochs "$EPOCHS" --train-batch-size "$TRAIN_BATCH_SIZE" --batch-size "$BATCH_SIZE" --max-configs "$MAX_CONFIGS" --test-modes "$TEST_MODES")
layers=(--c1-layers "$C1_LAYERS" --c2-layers "$C2_LAYERS" --c-chosen-layers "$C_CHOSEN_LAYERS" --ap-layers "$AP_LAYERS" --at-layers "$AT_LAYERS")
for seed in $SEEDS; do
    for method in $METHODS; do
        if [[ "$method" == standard && "$STAGE" == train ]]; then
            "$PYTHON" mcqa_train_grid_standard_das.py --seed "$seed" "${common[@]}" "$@"
        elif [[ "$STAGE" == train ]]; then
            "$PYTHON" mcqa_train_gradual_efficient_v2.py --method "$method" --seed "$seed" "${common[@]}" "${layers[@]}" "$@"
        elif [[ "$STAGE" == eval ]]; then
            "$PYTHON" mcqa_eval_saved_all_layers.py --method "$method" --seed "$seed" "${common[@]}" "${layers[@]}" "$@"
        else
            echo "STAGE must be train or eval" >&2
            exit 1
        fi
    done
done
