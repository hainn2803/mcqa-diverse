
import os
import sys
import json
import hashlib
import shutil
from pathlib import Path

import torch

dataset = Path(os.environ["DATASET"])
target = Path(os.environ["SDAS"])

sources = [
    Path("results_mcqa_3objects_sdas_sdas_seed1_ep10_cal200_parallel"),
    Path("results_mcqa_3objects_v4_full_balanced_sdas_seed1_ep10_cal200"),
]

expected = {
    "schema": "relative_sdas_v4",
    "seed": 1,
    "epochs": 10,
    "dim": 128,
    "lr": 0.01,
    "model": "meta-llama/Llama-3.1-8B",
    "dtype": "bfloat16",
    "loss": "full_vocab",
    "train_batch_size": 8,
    "eval_batch_size": 16,
    "dataset_sha256": hashlib.sha256(
        (dataset / "metadata.json").read_bytes()
    ).hexdigest(),
}

def log(*args):
    print(*args, file=sys.stderr, flush=True)

def compatible(settings):
    for key, value in expected.items():
        if settings.get(key) != value:
            return False
    return True

def copy_atomic(src, dst):
    tmp = dst.with_suffix(dst.suffix + ".copytmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)

target.mkdir(parents=True, exist_ok=True)
target_settings = target / "settings.json"

if target_settings.exists():
    settings = json.loads(target_settings.read_text())
    assert compatible(settings), "Local settings mismatch"

missing = []

for layer in range(24, 31):

    name = f"AT_L{layer}"
    dst = target / "trained_handles" / name

    if (dst / "das.pt").exists() and (dst / "metrics.json").exists():
        settings = json.loads(target_settings.read_text())
        ck = torch.load(
            dst / "das.pt",
            map_location="cpu",
            weights_only=True,
        )

        assert ck["signature"] == dict(
            settings, variable="AT", layer=layer
        )

        log(f"[LOCAL REUSE] {name}")
        continue

    if (dst / "progress.pt").exists() or (dst / "das.pt").exists():
        log(f"[LOCAL RESUME] {name}")
        missing.append(layer)
        continue

    reused = False

    for source in sources:

        stamp = source / "settings.json"

        if not stamp.exists():
            continue

        settings = json.loads(stamp.read_text())

        if not compatible(settings):
            continue

        if target_settings.exists():
            local_settings = json.loads(target_settings.read_text())

            if local_settings != settings:
                continue

        src = source / "trained_handles" / name

        if not (src / "das.pt").exists():
            continue

        if not (src / "metrics.json").exists():
            continue

        ck = torch.load(
            src / "das.pt",
            map_location="cpu",
            weights_only=True,
        )

        signature = dict(settings, variable="AT", layer=layer)

        if ck["signature"] != signature:
            continue

        dst.mkdir(parents=True, exist_ok=True)

        if not target_settings.exists():
            copy_atomic(stamp, target_settings)

        for filename in ["history.csv", "das.pt", "metrics.json"]:
            if (src / filename).exists():
                copy_atomic(src / filename, dst / filename)

        log(f"[SDAS REUSE] {name} from {source}")

        reused = True
        break

    if not reused:
        log(f"[SDAS MISSING] {name}")
        missing.append(layer)

print(" ".join(map(str, missing)))
