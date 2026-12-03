#!/bin/bash
#SBATCH --job-name=mcqa27_sdas
#SBATCH --account=bgvo-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gpus-per-node=1
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

set -e
cd "$SLURM_SUBMIT_DIR"
source /sw/rh9.4/python/miniforge3/etc/profile.d/conda.sh
conda activate MCQA
export PYTHONUNBUFFERED=1
PYTHON="$CONDA_PREFIX/bin/python"

SOURCE=data_mcqa_3objects_v4_full_balanced_seed0
if [ ! -f "$SOURCE/metadata.json" ]; then
    SOURCE=data_mcqa_3objects_delta_source_train800_cal200_test200_seed0
fi
if [ ! -f "$SOURCE/metadata.json" ]; then
    "$PYTHON" -u mcqa_dataset_3objects.py \
        --output "$SOURCE" --seed 0 --split-seed 0 \
        --n-train 800 --n-cal 200 --n-test 200 \
        --max-candidates 500000 --device cuda:0
fi

ROOT=results_mcqa_3objects_delta_grid27_ep10_train800_cal200_test200_seed0
"$PYTHON" -u mcqa_grid27_delta_ep10.py \
    --source-dataset "$SOURCE" --device cuda:0 \
    --method SDAS --output "$ROOT/sdas"
