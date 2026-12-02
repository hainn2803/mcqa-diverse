import json
from mcqa_relative_dataset import render

path = "data_relative_4objects_v3_seed0/cal/position_focused/Q.jsonl"

with open(path) as f:
    pairs = [json.loads(line) for line in f]

for p in pairs[:5]:
    print("=" * 60)
    print("BASE:")
    print(render(p["base"])[0])

    print("\nSOURCE:")
    print(render(p["source"])[0])

    print("\nBase values:", p["base_values"])
    print("Source values:", p["source_values"])
    print("Changed variables:", p["changed"])
    print("Counterfactual:", p["targets"])
    print("Y_cf:", p["y_cf"])