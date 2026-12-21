#!/usr/bin/env python3
"""Re-evaluate base and external replay from frozen three-object MCQA handles.

Controlled/sensitive: clean correct, answer-changing target, direct patch correct.
Invariance: all pairs, matching the restoration protocol. No training or readouts.
"""
import argparse
from collections import defaultdict
from functools import lru_cache
from itertools import product
import json
import os
from pathlib import Path
import random

import mcqa_dataset_3objects as data

DIMS = (32, 64, 128, 256)
CODES = {"SDAS": "SDAS", "GDAS-R": "GDAS_02-0202-020202", "GDAS-O": "GDAS_22-0022-000022"}
METHODS = tuple(CODES)
MODES = ("controlled", "sensitive", "invariance")
LAYERS = {f"O1L{o}_O2L{o}_O3L{o}_QL8_APL{ap}_ATL{at}":
          dict(zip(data.VARS, (o, o, o, 8, ap, at)))
          for o, ap, at in product((0, 2, 4), (10, 12, 14), (24, 27, 30))}
CONFIGS = tuple(LAYERS)
DESC = {v: ("Q", "AP", "AT") for v in data.OBJECT_VARS}
DESC.update(Q=("AP", "AT"), AP=("AT",))
PATHS = tuple((v.removesuffix("_swap"), d) for v in DESC for d in DESC[v])


def eligible_indices(mode, base, target, clean, direct):
    """Use the same upstream success set for all mediators and both replay metrics."""
    if mode == "invariance":
        if list(base) != list(target):
            raise ValueError("Invariance targets must equal the base answers")
        return list(range(len(base)))
    if mode not in MODES:
        raise ValueError(f"Unknown regime {mode}")
    return [i for i, (y, cf, y0, ya) in enumerate(zip(base, target, clean, direct, strict=True))
            if y0 == y and y != cf and ya == cf]


def dataset_path(args, dataset_id):
    if args.dataset:
        return args.dataset
    name = f"data_mcqa_3objects_v4_full_balanced_seed{args.seed}"
    candidates = [Path(name + suffix) for suffix in ("_800_200_400", "")]
    found = [p for p in candidates if (p / "metadata.json").is_file()]
    if len(found) > 1:
        for p in found:
            if data.sha(p / "metadata.json") == dataset_id:
                return p
        raise ValueError("Multiple datasets. Select the original TEST dataset with --dataset.")
    if not found:
        raise FileNotFoundError(f"Missing {name}[_800_200_400]/metadata.json. Use --dataset DIR.")
    return found[0]


def checkpoint_path(raw, folder, root):
    """Accept paths saved relative to the repo or run, and relocated grid caches."""
    p = Path(raw)
    # root = <repo>/<results>/dim<k>/<method>. A caller may use --root from elsewhere.
    repo = root.parent.parent.parent
    for parent in (folder, *folder.parents):
        if not parent.is_relative_to(repo):
            break
        if not p.is_absolute() and (parent / p).is_file():
            return (parent / p).resolve()
    if p.is_file():
        return p.resolve()
    if "trained_handles" in p.parts:
        i = p.parts.index("trained_handles")
        suffix = Path(*p.parts[i:])
        for parent in (folder, *folder.parents):
            if not parent.is_relative_to(root):
                break
            local = parent / ("cache" if i and p.parts[i-1] == "cache" else "") / suffix
            if local.is_file():
                return local.resolve()
    raise FileNotFoundError(f"{folder}/settings.json references missing checkpoint {p}")


def plan(args):
    root = (args.root / f"dim{args.dim}" / args.method).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    runs, options, test_sizes = {}, None, set()
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in ("cache", "readouts", "trained_handles", "logs")
                   and (d not in CODES.values() or d == CODES[args.method])]
        if "settings.json" not in files:
            continue
        path = Path(folder) / "settings.json"
        s = json.loads(path.read_text())
        if "config" not in s or "handles" not in s:
            continue
        if s.get("method", args.method) not in (args.method, CODES[args.method]):
            continue
        short = {v.removesuffix("_swap"): int(l) for v, l in s["config"].items()}
        tag = "_".join(f"{v}L{short[v]}" for v in ("O1", "O2", "O3", "Q", "AP", "AT"))
        if tag not in LAYERS:
            continue
        common = s.get("legacy_common", s)
        if int(common["dim"]) != args.dim or int(common["seed"]) != args.seed:
            continue
        readout = s.get("readout", {})
        current = dict(model=common["model"], dtype=common["dtype"], revision=common.get("revision"),
                       dataset_id=common.get("dataset_sha256"), pool_size=readout.get("recipient_pool_size", 1000),
                       sampling_batch_size=readout.get("batch_size", 16))
        if options is None:
            options = current
        if options != current:
            raise ValueError(f"Inconsistent experiment settings at {path}")
        metrics = path.with_name("metrics.json")
        if metrics.is_file():
            # Independent runs used 400 pairs. Some older grids sliced these banks to 200.
            raw = json.loads(metrics.read_text())
            for v in DESC:
                banks = raw.get(v) or raw.get(v.removesuffix("_swap"), {})
                for mode in MODES:
                    n = banks.get(mode, {}).get("direct_iia", {})
                    if isinstance(n, dict) and n.get("n") is not None:
                        test_sizes.add(int(n["n"]))
        handles = {}
        for v, layer in LAYERS[tag].items():
            h = s["handles"].get(v) or s["handles"][v.removesuffix("_swap")]
            if h["layer"] != layer:
                raise ValueError(f"{path}: wrong layer for {v}")
            handles[v] = checkpoint_path(h["checkpoint"], path.parent, root)
        if runs.setdefault(tag, handles) != handles:
            raise ValueError(f"Conflicting checkpoint paths for {tag} under {root}")
        dirs.clear()
    if missing := set(CONFIGS) - runs.keys():
        raise ValueError(f"{root}: {len(runs)}/27 configs, missing settings.json with handles "
                         f"for {min(missing)} and {len(missing)-1} others (seed {args.seed})")
    dataset = dataset_path(args, options["dataset_id"])
    meta = json.loads((dataset / "metadata.json").read_text())
    if meta["schema"] != data.SCHEMA or any(meta[k] != options[k] for k in ("model", "dtype")):
        raise ValueError(f"Check model, dtype and schema of {dataset}")
    if not args.dataset and meta.get("seed", args.seed) != args.seed:
        raise ValueError(f"Unexpected dataset seed in {dataset}. Specify the original TEST directory with --dataset.")
    if options["dataset_id"] and options["dataset_id"] != data.sha(dataset / "metadata.json"):
        print(f"[warning] {dataset} metadata differs from training. Verify the TEST pairs.", flush=True)
    sizes = set()
    for mode in MODES:
        for v in data.VARS if mode == "controlled" else DESC:
            bank = data.bank_path(dataset, "test", mode, v)
            if not bank.is_file():
                raise FileNotFoundError(bank)
            sizes.add(meta["banks"][str(bank.relative_to(dataset))]["n"])
    if len(sizes) != 1 or min(sizes) <= 0:
        raise ValueError(f"Inconsistent TEST bank sizes {sizes}")
    if test_sizes and test_sizes != sizes:
        raise ValueError(f"Grid used {test_sizes} TEST pairs per bank but {dataset} has {sizes}. "
                         "Choose the matching dataset with --dataset.")
    print(f"[27/27] {args.method} dim={args.dim} seed={args.seed}, {min(sizes)} pairs/bank, {dataset}", flush=True)
    return dataset, meta, options, runs


def recipient_plan(rows, var, mode, pool, seed, chunk):
    """Reproduce the grid's draws BEFORE masking, independent of GPU batch size."""
    import mcqa_if_3objects as iff
    from mcqa_sdas_3objects import stable_seed
    rng = random.Random(stable_seed(seed, var, mode, "recipients"))
    selected = {d: [] for d in DESC[var]}
    for start in range(0, len(rows), chunk):
        batch = rows[start:start + chunk]
        for d in DESC[var]:
            for p in batch:
                selected[d].append(iff.choose_recipient(pool, p, d, False, rng))
            # The original evaluator also drew one full permutation for each
            # "same" recipient. Advance the RNG without requiring such a match.
            for _ in batch:
                rng.sample(range(len(pool)), len(pool))
    return selected


def answers(logits, ids):
    return [data.LETTERS[i] for i in logits[:, ids].argmax(-1).tolist()]


def replay_groups(runs, var):
    """Each replay depends on only the upstream and mediator checkpoint, not the other layers."""
    groups = defaultdict(lambda: defaultdict(list))
    for tag in CONFIGS:
        paths = runs[tag]
        for d in DESC[var]:
            groups[paths[var]][d, paths[d]].append(tag)
    return groups


def evaluate_bank(model, tok, meta, rows, var, mode, pool, options, runs, load, args):
    import mcqa_if_3objects as iff
    from mcqa_sdas_3objects import batches

    ids, layout = meta["answer_ids"], meta["layout"]
    device, pad = args.device, tok.pad_token_id
    recipients = recipient_plan(rows, var, mode, pool, args.seed, options["sampling_batch_size"])
    base = [iff.encode(tok, p["base"], meta) for p in rows]
    source = [iff.encode(tok, p["source"], meta) for p in rows]
    targets = [p["targets"]["Y"] for p in rows]
    factual = [p["base_values"]["Y"] for p in rows]
    chunks = list(batches(len(rows), args.batch_size))
    clean = []
    if mode != "invariance":
        for ix in chunks:
            logits, _ = iff.forward(model, [base[i] for i in ix], {}, (), {}, device, pad)
            clean.extend(answers(logits, ids))
            del logits

    records, audit = [], []
    source_cache = {}
    for up, paths in replay_groups(runs, var).items():
        h = load(up, var, LAYERS[next(iter(paths.values()))[0]][var])
        # Source states depend on the layer/positions, not the learned basis.
        if h["layer"] not in source_cache:
            donors = []
            for ix in chunks:
                logits, states = iff.forward(model, [source[i] for i in ix], {var: h}, (var,), {},
                                             device, pad, [rows[i] for i in ix])
                donors.append(states[var])
                del logits
            source_cache[h["layer"]] = donors
        # One upstream forward captures all distinct requested downstream layers.
        downstream = {(d, LAYERS[tags[0]][d]) for (d, _), tags in paths.items()}
        eligible = []
        correct = dict.fromkeys(paths, 0)
        external = dict.fromkeys(paths, 0)
        for ix, donor in zip(chunks, source_cache[h["layer"]], strict=True):
            b = [base[i] for i in ix]
            batch = [rows[i] for i in ix]
            logits, states = capture_direct(model, b, batch, var, h, donor, downstream, device, pad)
            keep = eligible_indices(mode, [factual[i] for i in ix], [targets[i] for i in ix],
                                    [clean[i] for i in ix] if clean else [], answers(logits, ids))
            del logits
            if not keep:
                continue
            indices = [ix[j] for j in keep]
            eligible.extend(indices)
            for key, tags in paths.items():
                d, path = key
                layer = LAYERS[tags[0]][d]
                handle = {d: load(path, d, layer)}
                patch = {d: states[d, layer][keep]}
                # Start fresh: neither replay patches the upstream variable again.
                lb, _ = iff.forward(model, [base[i] for i in indices], handle, (), patch, device, pad)
                correct[key] += sum(y == targets[i] for y, i in zip(answers(lb, ids), indices, strict=True))
                del lb
                rec = [recipients[d][i] for i in indices]
                expected = [data.values(r[0], layout, {d: rows[i]["targets"][d]})["Y"]
                            for r, i in zip(rec, indices, strict=True)]
                le, _ = iff.forward(model, [r[1] for r in rec], handle, (), patch, device, pad)
                external[key] += sum(y == t for y, t in zip(answers(le, ids), expected, strict=True))
                del le
        n = len(eligible)
        audit.append(dict(upstream=str(up), configs=sorted({t for ts in paths.values() for t in ts}),
                          eligible_indices=eligible))
        for key, tags in paths.items():
            for tag in tags:
                for metric, k in (("B-Replay", correct[key]), ("E-Replay", external[key])):
                    records.append(dict(dim=args.dim, seed=args.seed, method=args.method, config=tag,
                                        regime=mode, intervention=var.removesuffix("_swap"), mediator=key[0],
                                        metric=metric, n_total=len(rows), n_eligible=n, correct=k,
                                        accuracy_pct=100*k/n if n else None,
                                        denominator="all" if mode == "invariance" else "successful_change"))
    return dict(records=records, audit=audit)


def capture_direct(model, examples, rows, var, h, donor, downstream, device, pad):
    """Capture each (mediator, layer) during the upstream patch, including multi-token AP."""
    import torch
    import mcqa_if_3objects as iff
    from mcqa_sdas_3objects import hidden

    states, hooks = {}, []
    index = torch.arange(len(rows), device=device)[:, None]

    def hook_for(d, layer):
        pos = torch.tensor([[x["positions"][k] for k in iff.keys(d)] for x in examples], device=device)
        def capture(module, inputs, output):
            states[d, layer] = hidden(output)[index, pos]
        return capture

    try:
        for d, layer in downstream:
            hooks.append(model.model.layers[layer].register_forward_hook(hook_for(d, layer)))
        logits, _ = iff.forward(model, examples, {var: h}, (), {var: donor}, device, pad, rows)
        return logits, states
    finally:
        for hook in hooks:
            hook.remove()


def load_checkpoint(path, var, layer, args, model, model_id):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=True)
    shape = (model.config.hidden_size * (4 if var == "AP" else 1), args.dim)
    if (ck["layer"] != layer or ck["variable"].removesuffix("_swap") != var.removesuffix("_swap")
            or ck["seed"] != args.seed or ck["model"] != model_id or tuple(ck["basis"].shape) != shape):
        raise ValueError(f"Expected {var} L{layer}, basis {shape}, seed {args.seed}, {model_id} at {path}")
    return dict(layer=layer, basis=ck["basis"].float().to(args.device))


def run(args):
    dataset, meta, options, runs = plan(args)
    if args.check:
        return
    import torch
    import mcqa_if_3objects as iff
    from mcqa_sdas_3objects import save_json, write_csv, stable_seed

    dest = args.out / f"dim{args.dim}" / args.method / f"seed{args.seed}"
    parts = dest / "banks"
    parts.mkdir(parents=True, exist_ok=True)
    stamp = dest / "settings.json"
    output = dest / "per_config.csv"
    checkpoints = {p for hs in runs.values() for p in hs.values()}
    info = dict(protocol="replay_successful_change_v1", seed=args.seed, dim=args.dim, method=args.method,
                dataset=str(dataset.resolve()), metadata=data.sha(dataset / "metadata.json"), **options,
                checkpoints={tag: {k: str(p) for k, p in hs.items()} for tag, hs in runs.items()},
                modified={str(p): p.stat().st_mtime_ns for p in checkpoints})
    paths = {(v, m): parts / f"{v}_{m}.json" for v, m in product(DESC, MODES)}
    if args.force or not stamp.exists() or json.loads(stamp.read_text()) != info:
        # Invalidate only this new replay run, never the training grid.
        stamp.unlink(missing_ok=True)
        output.unlink(missing_ok=True)
        for p in paths.values():
            p.unlink(missing_ok=True)
        save_json(stamp, info)
    pending = [(v, m) for (v, m), p in paths.items() if not p.exists()]
    if pending:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        output.unlink(missing_ok=True)
        revision = options["revision"]
        tok = AutoTokenizer.from_pretrained(meta["model"], revision=revision, use_fast=True)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        pool = iff.factual_pool(dataset, meta, tok, "test", options["pool_size"],
                                stable_seed(args.seed, "test", "if_pool"))
        model = AutoModelForCausalLM.from_pretrained(
            meta["model"], revision=revision, torch_dtype=getattr(torch, meta["dtype"])
        ).to(args.device).eval()
        model.requires_grad_(False)

        @lru_cache(maxsize=24)
        def load(path, var, layer):
            return load_checkpoint(path, var, layer, args, model, meta["model"])

        with torch.inference_mode():
            for i, (v, mode) in enumerate(pending, 1):
                rows = data.read_bank(dataset, meta, "test", mode, v)
                bank = evaluate_bank(model, tok, meta, rows, v, mode, pool, options, runs, load, args)
                bank["pair_ids"] = [row["pair_id"] for row in rows]
                save_json(paths[v, mode], bank)
                ns = [r["n_eligible"] for r in bank["records"]]
                print(f"[{i}/{len(pending)}] {v} {mode}: {min(ns)}-{max(ns)}/{len(rows)} eligible", flush=True)
    records = [r for p in paths.values() for r in json.loads(p.read_text())["records"]]
    if len(records) != len(CONFIGS)*len(MODES)*len(PATHS)*2:
        raise ValueError(f"Incomplete replay cache in {parts}. Re-run with --force.")
    write_csv(output, records)
    print(f"[DONE] {len(records)} rows -> {output}")


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--root", type=Path, default=Path("results_mcqa_3objects_independent"))
    p.add_argument("--out", type=Path, default=Path("results_mcqa_3objects_replay"))
    p.add_argument("--dataset", type=Path, help="Original v4 dataset directory containing metadata.json")
    p.add_argument("--dim", required=True, type=int, choices=DIMS)
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=16, help="Forward batch size only")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--check", action="store_true", help="Verify grid manifests, checkpoint paths and TEST banks only")
    p.add_argument("--force", action="store_true", help="Recompute even completed replay banks")
    args = p.parse_args()
    if args.batch_size < 1 or args.root.resolve() == args.out.resolve():
        p.error("Use a positive batch size and a separate replay output directory.")
    try:
        run(args)
    except (OSError, ValueError, KeyError) as e:
        p.exit(1, f"[{args.method} dim{args.dim}] {e}\n")


if __name__ == "__main__":
    main()
