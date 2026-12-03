#!/bin/bash
#SBATCH --job-name=mcqa3_original
#SBATCH --account=bgvo-delta-gpu
#SBATCH --partition=gpuA100x4,gpuA100x8,gpuH200x8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gpus-per-node=1
#SBATCH --time=09:00:00
#SBATCH --output=mcqa3_original_%j.out
#SBATCH --error=mcqa3_original_%j.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

# Use the Python 3.12 MCQA environment on Delta. PYTHON can override it.
if [ -z "${PYTHON:-}" ]; then
    source /sw/rh9.4/python/miniforge3/etc/profile.d/conda.sh
    conda activate MCQA
    PYTHON="$CONDA_PREFIX/bin/python"
fi
set -u
export PYTHON
export PYTHONUNBUFFERED=1
export SEED=${SEED:-0}
export DATASET=${DATASET:-data_mcqa_3objects_v4_full_balanced_seed${SEED}}
export SDAS=${SDAS:-results_mcqa_3objects_v4_full_balanced_sdas_seed${SEED}}
export SDAS_IF=${SDAS_IF:-results_mcqa_3objects_v4_full_balanced_if_seed${SEED}}
export OUTPUT=results_mcqa_3objects_grid_test200_seed0

# Same source code and hyperparameters as the BioHPC grid.
# Python >= 3.12 is needed by the current f-string syntax in mcqa_plan_3objects.py.
"$PYTHON" -c 'import sys; assert sys.version_info >= (3,12), "Python >= 3.12 required"; print(sys.executable, sys.version)'
nvidia-smi
printf 'METHODS=original SEED=%s\nDATASET=%s\nSDAS=%s\nOUTPUT=%s\n' "$SEED" "$DATASET" "$SDAS" "$OUTPUT"

# Reuse the exact dataset and selected SDAS checkpoints from BioHPC.
# Fail before running the grid if any prerequisite is missing: no SDAS training.
"$PYTHON" - <<'PY_CHECK'
import hashlib
import json
import os
from pathlib import Path

root = Path(os.environ['SDAS'])
metadata = Path(os.environ['DATASET']) / 'metadata.json'
settings_path = root / 'settings.json'
for path in (metadata, settings_path):
    if not path.is_file():
        raise SystemExit(f'Missing prerequisite: {path}. Copy the original BioHPC run first.')
settings = json.loads(settings_path.read_text())
assert settings['dataset_sha256'] == hashlib.sha256(metadata.read_bytes()).hexdigest(), 'Dataset/SDAS mismatch'
expected = dict(seed=int(os.environ['SEED']), model='meta-llama/Llama-3.1-8B', dtype='bfloat16', dim=128, epochs=20, lr=0.01, loss='full_vocab', train_batch_size=8, eval_batch_size=16)
for key, value in expected.items():
    if settings.get(key) != value:
        raise SystemExit(f'SDAS setting mismatch: {key}: {settings.get(key)} != {value}')
layers = {
    'O1_swap': [0, 1, 2, 3],
    'O2_swap': [0, 1, 2, 3],
    'O3_swap': [0, 1, 2, 3],
    'Q': [8],
    'AP': [11, 12, 13],
    'AT': list(range(24, 31)),
}
missing = []
for var, selected in layers.items():
    for layer in selected:
        folder = root / 'trained_handles' / f'{var}_L{layer}'
        for name in ('das.pt', 'metrics.json'):
            if not (folder / name).is_file():
                missing.append(str(folder / name))
if missing:
    raise SystemExit('Missing SDAS prerequisites (no retraining):\n' + '\n'.join(missing))
print('All 23 selected SDAS checkpoints are present. No SDAS training needed.', flush=True)
PY_CHECK

# The grid processes methods in order, so readout starts only after full finishes.
# Both methods share one cache, with only one writer. Restart this job to resume.
"$PYTHON" mcqa_grid_original_resume.py --dataset "$DATASET" --sdas-root "$SDAS" --sdas-if-root "$SDAS_IF" --output "$OUTPUT" --seed "$SEED" \
    --o-layers 0 1 2 3 \
    --q-layers 8 \
    --ap-layers 11 12 13 \
    --at-layers 24 25 26 27 28 29 30 \
    --methods original \
    --device cuda:0 --init random --cal-selection min \
    --epochs 20 --lr 0.01 \
    --train-batch-size 8 --eval-batch-size 16 \
    --batch-size 16 \
    --readout-epochs 50 --readout-train-size 1300 \
    --readout-cal-size 520 --recipient-pool-size 1000
