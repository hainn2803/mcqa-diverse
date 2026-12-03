#!/bin/bash
#SBATCH --job-name=mcqa3_original_s1_at
#SBATCH --account=bgvo-delta-gpu
#SBATCH --partition=gpuA100x4,gpuA100x8,gpuH200x8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gpus-per-node=1
#SBATCH --time=24:00:00
#SBATCH --output=mcqa3_original_s1_ep10_cal200_atonly_%j.out
#SBATCH --error=mcqa3_original_s1_ep10_cal200_atonly_%j.err

METHOD=original

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

source /sw/rh9.4/python/miniforge3/etc/profile.d/conda.sh
conda activate MCQA

set -u

export PYTHON="$CONDA_PREFIX/bin/python"
export PYTHONUNBUFFERED=1
export SEED=1

EPOCHS=10
N_CAL=200

export DATASET=data_mcqa_3objects_v4_full_balanced_seed1_cal200

export SDAS=results_mcqa_3objects_sdas_${METHOD}_seed1_ep10_cal200_atonly
export SDAS_IF=results_mcqa_3objects_if_${METHOD}_seed1_ep10_cal200_atonly
export OUTPUT=results_mcqa_3objects_grid_${METHOD}_test200_seed1_ep10_cal200_atonly

echo "START: $(date)"
echo "METHOD=$METHOD"
echo "SEED=$SEED"
echo "EPOCHS=$EPOCHS"
echo "N_CAL=$N_CAL"
echo "OUTPUT=$OUTPUT"

nvidia-smi

# Generate shared dataset only once.
# Lock prevents concurrent dataset writes.

(
    flock -x 9

    if [ ! -f "$DATASET/metadata.json" ]; then
        "$PYTHON" mcqa_dataset_3objects.py \
            --output "$DATASET" \
            --model meta-llama/Llama-3.1-8B \
            --dtype bfloat16 \
            --device cuda:0 \
            --seed "$SEED" \
            --split-seed 0 \
            --n-train 800 \
            --n-cal "$N_CAL" \
            --n-test 400 \
            --batch-size 16 \
            --max-candidates 500000
    fi

) 9>"${DATASET}.lock"

# Prepare independent SDAS checkpoints.
# Explicitly set 10 epochs instead of the default 20.

for var in AT
do
    case "$var" in
        Q)  layers="8" ;;
        AT)
            layers=$("$PYTHON" reuse_sdas_at_seed1.py)

            if [ -z "$layers" ]; then
                echo "[SDAS REUSE] All AT handles available"
                continue
            fi

            echo "[SDAS TRAIN] Missing layers: $layers"
            ;;
        AP) layers="11 12 13" ;;
        *)  layers="0 1 2 3" ;;
    esac

    "$PYTHON" mcqa_sdas_3objects.py \
        --dataset "$DATASET" \
        --output "$SDAS" \
        --model meta-llama/Llama-3.1-8B \
        --dtype bfloat16 \
        --device cuda:0 \
        --variables "$var" \
        --layers $layers \
        --seed "$SEED" \
        --epochs "$EPOCHS" \
        --dim 128 \
        --lr 0.01 \
        --loss full_vocab \
        --train-batch-size 8 \
        --eval-batch-size 16
done

echo "[SDAS HANDLES READY] $(date)"

if [ "$METHOD" = "sdas" ]; then
    GRID_METHOD=SDAS
else
    GRID_METHOD="$METHOD"
fi

# Train and evaluate all 84 configurations.

"$PYTHON" mcqa_grid_3objects_atonly.py \
    --dataset "$DATASET" \
    --sdas-root "$SDAS" \
    --sdas-if-root "$SDAS_IF" \
    --output "$OUTPUT" \
    --seed "$SEED" \
    --o-layers 0 1 2 3 \
    --q-layers 8 \
    --ap-layers 11 12 13 \
    --at-layers 24 25 26 27 28 29 30 \
    --methods "$GRID_METHOD" \
    --device cuda:0 \
    --init random \
    --cal-selection min \
    --epochs "$EPOCHS" \
    --lr 0.01 \
    --train-batch-size 8 \
    --eval-batch-size 16 \
    --batch-size 16 \
    --readout-epochs 50 \
    --readout-train-size 1300 \
    --readout-cal-size 520 \
    --recipient-pool-size 1000

echo "FINISH: $(date)"

