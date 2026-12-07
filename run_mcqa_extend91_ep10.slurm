#!/bin/bash
#SBATCH --job-name=mcqa91_s0
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100|h200"
#SBATCH --array=24-30
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=mcqa91_s0_%A_%a.out
#SBATCH --error=mcqa91_s0_%A_%a.err
set -eo pipefail
module load anaconda/2025.06.0
eval "$(conda shell.bash hook)"
conda activate ~/workspace/condaenv/MCQA
cd ~/workspace/mcqa-diverse
python -u mcqa_grid_extend91_ep10.py --at "$SLURM_ARRAY_TASK_ID"
