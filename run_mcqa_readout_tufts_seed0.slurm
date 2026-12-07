#!/bin/bash
#SBATCH --job-name=mcqa_readout_s0
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="h200|a100"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=5:00:00
#SBATCH --output=mcqa_readout_s0_%j.out
#SBATCH --error=mcqa_readout_s0_%j.err


set -eo pipefail

module load anaconda/2025.06.0
eval "$(conda shell.bash hook)"
conda activate ~/workspace/condaenv/MCQA

cd ~/workspace/mcqa-diverse

export PYTHON="$CONDA_PREFIX/bin/python"
export PYTHONUNBUFFERED=1
export SEED=0

export DATASET=data_mcqa_3objects_v4_full_balanced_seed0
export SDAS=results_mcqa_3objects_v4_full_balanced_sdas_seed0
export SDAS_IF=results_mcqa_3objects_v4_full_balanced_if_seed0
export OUTPUT=results_mcqa_3objects_grid_readout_test200_seed0

echo "START: $(date)"
nvidia-smi

bash run_3objects_grid.sh \
    --o-layers 0 1 2 3 \
    --q-layers 8 \
    --ap-layers 11 12 13 \
    --at-layers 24 25 26 27 28 29 30 \
    --methods readout \
    --device cuda:0 \
    --init random \
    --cal-selection min \
    --epochs 10 \
    --lr 0.01 \
    --train-batch-size 8 \
    --eval-batch-size 16 \
    --batch-size 16 \
    --readout-epochs 50 \
    --readout-train-size 1300 \
    --readout-cal-size 520 \
    --recipient-pool-size 1000

echo "FINISH: $(date)"