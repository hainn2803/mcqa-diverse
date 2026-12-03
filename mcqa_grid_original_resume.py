import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

import mcqa_grid_3objects as grid

root = Path("results_mcqa_3objects_grid_test200_seed0")
ref = Path("results_mcqa_3objects_grid_readout_test200_seed0")

old = json.loads((root / "cache/settings.json").read_text())
new = json.loads((ref / "cache/settings.json").read_text())

revision = old["revision"]
model_name = old["model"]

expected = json.loads(json.dumps(old))
expected["revision"] = new["revision"]
expected["training"]["revision"] = new["training"]["revision"]
assert expected == new, "Unexpected signature mismatch"

modules = [
    grid.data,
    grid.sdas,
    grid.iff,
    grid.gdas,
    grid.plan,
    grid.caching,
]

code = {}
for module in modules:
    code[module.__name__] = grid.data.sha(Path(module.__file__))

code["grid"] = grid.data.sha(Path(grid.__file__))
assert code == old["code"], "Source code mismatch"

config = hf_hub_download(
    model_name,
    "config.json",
    revision=revision,
    local_files_only=True,
)

assert Path(config).parent.name == revision

print("[CHECK OK] Model revision:", revision, flush=True)
print("[CHECK OK] Cache and source signatures match", flush=True)

method_dir = root / "GDAS_22-0022-000022"
completed = sum(
    grid.caching.complete(p.parent)
    for p in method_dir.glob("*/complete.json")
)
print(f"[CHECK OK] Original completed: {completed}/84", flush=True)

if "--check" in sys.argv:
    sys.exit(0)

load_model = AutoModelForCausalLM.from_pretrained
load_tokenizer = AutoTokenizer.from_pretrained

def pinned_model(cls, name, *args, **kwargs):
    kwargs["revision"] = revision
    model = load_model(name, *args, **kwargs)
    model.config._commit_hash = revision
    return model

def pinned_tokenizer(cls, name, *args, **kwargs):
    kwargs["revision"] = revision
    return load_tokenizer(name, *args, **kwargs)

AutoModelForCausalLM.from_pretrained = classmethod(pinned_model)
AutoTokenizer.from_pretrained = classmethod(pinned_tokenizer)

grid.main()
