#!/bin/bash -l
#SBATCH --job-name=mcqa27
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="h200|a100"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -eo pipefail

module load anaconda/2025.06.0
eval "$(conda shell.bash hook)"
conda activate ~/workspace/condaenv/MCQA

cd ~/workspace/mcqa-diverse

METHOD=${1:?Specify method}

export PYTHON="$CONDA_PREFIX/bin/python"
export PYTHONUNBUFFERED=1
export SEED=0
export DATASET=data_mcqa_3objects_v4_full_balanced_seed0
export SDAS=results_mcqa_3objects_v4_full_balanced_sdas_seed0
export SDAS_IF=results_mcqa_3objects_v4_full_balanced_if_seed0
export OUTPUT=results_mcqa_3objects_tufts_grid27_ep10_seed0/$METHOD

# Verify existing SDAS checkpoints
for var in O1_swap O2_swap O3_swap Q AP AT; do
    case "$var" in
        Q)  layers="8" ;;
        AP) layers="10 12 14" ;;
        AT) layers="23 27 31" ;;
        *)  layers="0 2 4" ;;
    esac

    for l in $layers; do
        path="$SDAS/trained_handles/${var}_L${l}/das.pt"
        if [ ! -f "$path" ]; then
            echo "Missing SDAS checkpoint: $path"
            exit 1
        fi
    done
done

echo "All 16 SDAS checkpoints are available."
echo "START: $(date)"
nvidia-smi

bash run_3objects_grid.sh \
    --o-layers 0 2 4 \
    --q-layers 8 \
    --ap-layers 10 12 14 \
    --at-layers 23 27 31 \
    --methods "$METHOD" \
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
