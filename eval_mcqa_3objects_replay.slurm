#!/bin/bash
#SBATCH --job-name=mcqa3_replay
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="h200|a100"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
exec "${PYTHON:-$HOME/workspace/condaenv/MCQA/bin/python}" -u eval_mcqa_3objects_replay.py "$@"
