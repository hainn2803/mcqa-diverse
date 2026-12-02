from pathlib import Path
import json

root = Path("results_mcqa_3objects_grid_test200_seed0")

for path in root.glob("GDAS_*/*/settings.json"):
    data = json.loads(path.read_text())
    method = path.parent.parent.name
    c = data["config"]

    ap_w, q_w, o_w = method.removeprefix("GDAS_").split("-")

    names = {
        "AP": f"AP_{c['AP']}_AT_{c['AT']}_{ap_w}",
        "Q": f"Q_{c['Q']}_AP_{c['AP']}_AT_{c['AT']}_{q_w}",
    }

    for i in range(1, 4):
        v = f"O{i}_swap"
        names[v] = (
            f"O{i}_{c[v]}_Q_{c['Q']}_"
            f"AP_{c['AP']}_AT_{c['AT']}_{o_w}"
        )

    folder = root / "named_handles" / method
    folder.mkdir(parents=True, exist_ok=True)

    for v, name in names.items():
        target = Path(data["handles"][v]["checkpoint"]).resolve().parent
        link = folder / name

        if not link.is_symlink() and not link.exists():
            link.symlink_to(target, target_is_directory=True)