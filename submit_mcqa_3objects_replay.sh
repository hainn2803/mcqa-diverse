#!/bin/bash
# One GPU job per dimension and method. Set DIM=32 METHOD=SDAS for one job.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
job=eval_mcqa_3objects_replay.slurm
dims=(32 64 128 256)
methods=(SDAS GDAS-R GDAS-O)
if [[ -n ${DIM:-} ]]; then dims=("$DIM"); fi
if [[ -n ${METHOD:-} ]]; then methods=("$METHOD"); fi
seed=${SEED:-0}

check_only=0
extra=()
for arg in "$@"; do
    case "$arg" in
        --check) check_only=1 ;;
        --dim*|--method*|--seed*)
            echo 'Use DIM, METHOD and SEED environment variables to select jobs.' >&2
            exit 2 ;;
        -h|--help)
            echo 'Usage: [DIM=32] [METHOD=SDAS] [SEED=0] [WALLTIME=01:00:00] bash submit_mcqa_3objects_replay.sh [--check] [--root DIR] [--dataset DIR] [--out DIR] [--batch-size N] [--force]'
            exit 0 ;;
        *) extra+=("$arg") ;;
    esac
done

# Check every requested run on the login node before allocating any GPUs.
failed=0
for phase in check submit; do
    for dim in "${dims[@]}"; do
        for method in "${methods[@]}"; do
            args=(--dim "$dim" --method "$method" --seed "$seed" "${extra[@]}")
            if [[ $phase == check ]]; then
                SLURM_SUBMIT_DIR="$PWD" bash "$job" --check "${args[@]}" || failed=1
            else
                sbatch --time="${WALLTIME:-01:00:00}" --job-name="replay3_${method}_d${dim}_s${seed}" \
                    "$job" "${args[@]}"
            fi
        done
    done
    if (( failed )); then echo 'Preflight failed. No jobs submitted.' >&2; exit 1; fi
    if (( check_only )); then exit 0; fi
done
