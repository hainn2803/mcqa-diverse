#!/bin/bash
#SBATCH --job-name=mcqa3_extra76
#SBATCH --account=bgvo-delta-gpu
#SBATCH --partition=gpuA100x4,gpuA100x8,gpuH200x8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gpus-per-node=1
#SBATCH --time=28:00:00
#SBATCH --output=mcqa3_extra76_%j.out
#SBATCH --error=mcqa3_extra76_%j.err

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

source /sw/rh9.4/python/miniforge3/etc/profile.d/conda.sh
conda activate MCQA

export PYTHONUNBUFFERED=1

python -u mcqa_grid_extra76_ep10.py \
    --dataset data_mcqa_3objects_v4_full_balanced_seed0 \
    --sdas-root results_mcqa_3objects_v4_full_balanced_sdas_seed0 \
    --output results_mcqa_3objects_grid_test200_seed0 \
    --config configs_remaining76.json \
    --seed 0 \
    --methods SDAS original \
    --epochs 10 \
    --device cuda:0 \
    --init random \
    --cal-selection min \
    --lr 0.01 \
    --train-batch-size 8 \
    --eval-batch-size 16 \
    --batch-size 16 \
    --readout-epochs 50 \
    --readout-train-size 1300 \
    --readout-cal-size 520 \
    --recipient-pool-size 1000
