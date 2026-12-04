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
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ -z "${PYTHON:-}" ]; then
    source /sw/rh9.4/python/miniforge3/etc/profile.d/conda.sh
    conda activate MCQA
    PYTHON="$CONDA_PREFIX/bin/python"
fi
export PYTHONUNBUFFERED=1
"$PYTHON" -c 'import sys; assert sys.version_info >= (3,12), "Python >= 3.12 required"'
nvidia-smi
# Avoid two copies of this extension writing to the same root simultaneously.
flock -n .mcqa_expand76_seed0.lock "$PYTHON" -u mcqa_grid_expand76_warn.py
