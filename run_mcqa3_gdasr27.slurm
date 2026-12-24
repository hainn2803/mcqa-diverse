#!/bin/bash -l
#SBATCH --job-name=mcqa3_gdasr27
#SBATCH --array=32,64,128,256
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="h200|a100"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err

set -eo pipefail
module load anaconda/2025.06.0
eval "$(conda shell.bash hook)"
conda activate ~/workspace/condaenv/MCQA
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONUNBUFFERED=1

DIM=${SLURM_ARRAY_TASK_ID:?Submit with sbatch}
case "$DIM" in 32|64|128|256) ;; *) echo "Invalid dimension $DIM" >&2; exit 1;; esac
DATASET=data_mcqa_3objects_v4_full_balanced_seed0
ROOT=results_mcqa_3objects_gdasr27_seed0
OUTPUT="$ROOT/dim$DIM/GDAS-R"
AT_ROOT="results_mcqa_3objects_independent/dim$DIM/GDAS-R"

# Reuse just the three frozen AT handles from the seed-0 independent run.
python - "$AT_ROOT" "$DIM" "$DATASET" <<'PY'
import json, sys
from pathlib import Path

root, dim, dataset = sys.argv[1:]
settings = json.loads((Path(root) / "settings.json").read_text())
if (settings["dim"], settings["seed"], settings["epochs"]) != (int(dim), 0, 10):
    raise SystemExit(f"Expected d={dim}, seed 0, 10-epoch AT in {root}")
for layer in (24, 27, 30):
    path = Path(root) / "trained_handles" / f"AT_L{layer}" / "das.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
meta = json.loads((Path(dataset) / "metadata.json").read_text())
for key, info in meta["banks"].items():
    if key.startswith(("test/controlled/", "test/sensitive/", "test/invariance/")) and info["n"] != 400:
        raise SystemExit(f"Expected 400 test pairs in {key}")
PY

python mcqa_grid_3objects_atonly.py \
    --dataset "$DATASET" --sdas-root "$AT_ROOT" --output "$OUTPUT/evaluation" \
    --seed 0 --methods 02-0002-000002 --max-configs 27 --full-test \
    --o-layers 0 2 4 --q-layers 8 --ap-layers 10 12 14 --at-layers 24 27 30 \
    --init random --epochs 20 --cal-selection min --lr 0.01 \
    --train-batch-size 8 --eval-batch-size 16 --batch-size 16

python read_mcqa_3objects.py --root "$ROOT" --dim "$DIM" --method GDAS-R --restore direct_correct
