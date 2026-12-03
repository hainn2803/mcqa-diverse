import sys
import shutil
import uuid
from pathlib import Path

import mcqa_grid_3objects as grid

cache = grid.caching
iff = grid.iff

output = Path(sys.argv[sys.argv.index("--output") + 1]).resolve()
backup = output.parent / (output.name + "_quarantine")

def quarantine(path):
    path = Path(path).resolve()

    if path != output and output not in path.parents:
        raise ValueError(f"Refusing to move external path: {path}")

    target = backup / uuid.uuid4().hex / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    path.rename(target)

    print(f"[CACHE FALLBACK] {path} -> {target}", flush=True)
    return target

# Global cache and configuration signatures.
original_stamp = cache.checked_stamp

def safe_stamp(path, sig):
    try:
        return original_stamp(path, sig)
    except ValueError as exc:
        if not str(exc).startswith("Signature mismatch:"):
            raise

        path = Path(path).resolve()

        if path == output / "cache" / "settings.json":
            quarantine(output)
        else:
            folder = path.parent
            saved = quarantine(folder)

            request = saved / "request.json"
            if path.name == "settings.json" and request.exists():
                folder.mkdir(parents=True, exist_ok=True)
                shutil.copy2(request, folder / "request.json")

        return original_stamp(path, sig)

cache.checked_stamp = safe_stamp

# GDAS checkpoints and training progress.
original_train = cache.HandleCache.get_trained

def safe_train(self, v, h, handles, method):
    try:
        return original_train(self, v, h, handles, method)
    except ValueError as exc:
        message = str(exc)

        prefixes = (
            "Checkpoint signature mismatch:",
            "Checkpoint mismatch:",
            "Progress signature mismatch:",
        )

        if not message.startswith(prefixes):
            raise

        path = Path(message.split(":", 1)[1].strip())
        quarantine(path.parent)

        print(f"[RETRAIN] {v} L{h['layer']}", flush=True)
        return original_train(self, v, h, handles, method)

cache.HandleCache.get_trained = safe_train

# Readout checkpoints.
original_readout = iff.fit_readout

def safe_readout(model, var, h, pools, meta, args, pad, path, signature):
    try:
        return original_readout(
            model, var, h, pools, meta, args, pad, path, signature
        )
    except ValueError as exc:
        if not str(exc).startswith("Readout signature differs:"):
            raise

        quarantine(path)

        print(f"[REFIT READOUT] {var} L{h['layer']}", flush=True)
        return original_readout(
            model, var, h, pools, meta, args, pad, path, signature
        )

iff.fit_readout = safe_readout

grid.main()
