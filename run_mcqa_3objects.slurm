#!/bin/bash
#SBATCH --job-name=mcqa3
#SBATCH --account=bgvo-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gpus-per-node=1
#SBATCH --time=12:00:00
#SBATCH --output=mcqa3_%j.out
#SBATCH --error=mcqa3_%j.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

# Use the existing PLOT environment on Delta. PYTHON can override it.
if [ -z "${PYTHON:-}" ]; then
    source /sw/rh9.4/python/miniforge3/etc/profile.d/conda.sh
    conda activate PLOT
    PYTHON="$CONDA_PREFIX/bin/python"
fi
set -u
export PYTHON
export PYTHONUNBUFFERED=1
export SEED=${SEED:-0}
export DATASET=${DATASET:-data_mcqa_3objects_v4_full_balanced_seed${SEED}}
export SDAS=${SDAS:-results_mcqa_3objects_v4_full_balanced_sdas_seed${SEED}}
export SDAS_IF=${SDAS_IF:-results_mcqa_3objects_v4_full_balanced_if_seed${SEED}}
export OUTPUT=${OUTPUT:-results_mcqa_3objects_grid_test200_seed${SEED}}

# original: SDAS + GDAS Original; full: GDAS Full only; sdas: SDAS only.
MODE=${1:-original}
case "$MODE" in
    original) METHODS=(SDAS original) ;;
    full) METHODS=(full) ;;
    sdas) METHODS=(SDAS) ;;
    *) echo "Usage: sbatch run_mcqa_3objects.slurm [original|full|sdas]" >&2; exit 2 ;;
esac

# Same source code and hyperparameters as the BioHPC grid.
# Python >= 3.12 is needed by the current f-string syntax in mcqa_plan_3objects.py.
"$PYTHON" -c 'import sys; assert sys.version_info >= (3,12), "Python >= 3.12 required"; print(sys.executable, sys.version)'
nvidia-smi
printf 'MODE=%s SEED=%s\nDATASET=%s\nSDAS=%s\nOUTPUT=%s\n' "$MODE" "$SEED" "$DATASET" "$SDAS" "$OUTPUT"

if [ ! -f "$DATASET/metadata.json" ]; then
    "$PYTHON" mcqa_dataset_3objects.py \
        --output "$DATASET" \
        --model meta-llama/Llama-3.1-8B \
        --dtype bfloat16 --device cuda:0 \
        --seed "$SEED" --split-seed 0 \
        --n-train 800 --n-cal 400 --n-test 400 \
        --batch-size 16 --max-candidates 500000
fi

# The grid runner trains only missing SDAS handles, with dim=128,
# epochs=20, lr=0.01, full_vocab loss, train/eval batch sizes=8/16.
# The current mcqa_cache_3objects.py uses rows[:200] for IF evaluation.
bash run_3objects_grid.sh \
    --o-layers 0 1 2 3 \
    --q-layers 8 \
    --ap-layers 11 12 13 \
    --at-layers 24 25 26 27 28 29 30 \
    --methods "${METHODS[@]}" \
    --device cuda:0 --init random --cal-selection min \
    --epochs 20 --lr 0.01 \
    --train-batch-size 8 --eval-batch-size 16 \
    --batch-size 16 \
    --readout-epochs 50 --readout-train-size 1300 \
    --readout-cal-size 520 --recipient-pool-size 1000
