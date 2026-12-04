#!/usr/bin/env python3
"""Extend seed 0 by exactly 76 configs, GDAS 10 epochs, same result root.
Signature discrepancies are warnings; incompatible derived cache entries are
archived and recomputed. The original 84 configuration folders are untouched.
"""
import argparse
import csv
import json
import shutil
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import mcqa_grid_3objects as grid

data, sdas, iff, gdas, plan, caching = (
    grid.data, grid.sdas, grid.iff, grid.gdas, grid.plan, grid.caching
)

ROOT = Path("results_mcqa_3objects_grid_test200_seed0")
SDAS = Path("results_mcqa_3objects_v4_full_balanced_sdas_seed0")
DATASET = Path("data_mcqa_3objects_v4_full_balanced_seed0")
SDAS_IF = Path("results_mcqa_3objects_v4_full_balanced_if_seed0")
METHODS = ("SDAS", "original")


def warn(message):
    print(f"[WARNING] {message}", flush=True)


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    sdas.save_json(path, obj)


def configurations():
    configs = []
    for o, ap, at in product(range(5), range(11, 15), range(23, 31)):
        if o <= 3 and ap <= 13 and at >= 24:
            continue
        configs.append(dict(O1_swap=o, O2_swap=o, O3_swap=o, Q=8, AP=ap, AT=at))
    assert len(configs) == 76
    return configs


def archive(folder):
    folder = Path(folder)
    if not folder.exists():
        return
    if not folder.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError(f"Refusing to archive outside output: {folder}")
    backup = ROOT / "extra76_backups" / (folder.name + "_" + uuid4().hex)
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(folder), str(backup))
    warn(f"Archived {folder} -> {backup}")


def same_file_hashes(folder):
    marker = folder / "complete.json"
    if not marker.is_file():
        return False
    try:
        stamp = read(marker)
        for name in ("metrics.csv", "metrics.json"):
            path = folder / name
            if not path.is_file() or stamp.get(name) != data.sha(path):
                return False
        return True
    except (OSError, ValueError):
        return False


def rebuild(method_dir, new_tags):
    rows = []
    count = 0
    legacy = 0
    for path in sorted(method_dir.glob("*/metrics.csv")):
        if not same_file_hashes(path.parent):
            warn(f"Not including incomplete or hash-mismatched metrics: {path.parent}")
            continue
        if not caching.complete(path.parent):
            legacy += 1
            if path.parent.name in new_tags:
                warn(f"New configuration has a different evaluation identity: {path.parent}")
        with path.open(newline="") as f:
            rows.extend(csv.DictReader(f))
        count += 1
    if legacy:
        warn(f"{method_dir.name}: retaining {legacy} hash-verified results with legacy evaluation identity; distinguish these in paper analysis.")
    sdas.write_csv(method_dir / "summary.csv", rows)
    print(f"[SUMMARY] {method_dir.name}: {count} complete configurations", flush=True)


def load_sdas(root, var, layer, settings, model, device):
    path = root / "trained_handles" / f"{var}_L{layer}" / "das.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    expected = dict(settings, variable=var, layer=layer)
    if ck.get("signature") != expected:
        warn(f"SDAS checkpoint signature mismatch: {path}; using existing checkpoint")
    shape = (model.config.hidden_size * (4 if var == "AP" else 1), settings["dim"])
    if tuple(ck["basis"].shape) != shape:
        raise ValueError(f"Incompatible basis shape: {path}, expected {shape}")
    return dict(ck, basis=ck["basis"].float().to(device), sha256=data.sha(path))


def preflight(configs):
    meta_path = DATASET / "metadata.json"
    meta = read(meta_path)
    settings = read(SDAS / "settings.json")
    old_path = ROOT / "cache/settings.json"
    old = read(old_path) if old_path.is_file() else {}
    if not old:
        warn(f"Missing old cache settings: {old_path}; cannot pin old model revision")
    actual_hash = data.sha(meta_path)
    if settings.get("dataset_sha256") != actual_hash:
        warn("Dataset/SDAS metadata hash mismatch; using current dataset with existing handles")
    if old.get("dataset_sha256", actual_hash) != actual_hash:
        warn("Current dataset differs from the old grid dataset")
    if meta.get("schema") != data.SCHEMA or settings.get("schema") != "relative_sdas_v4":
        warn("Dataset or SDAS schema mismatch")
    for k in ("model", "dtype"):
        if meta.get(k) != settings.get(k):
            warn(f"Dataset/SDAS {k} mismatch")
    if settings.get("seed") != 0:
        warn(f"SDAS seed mismatch: {settings.get('seed')}; GDAS seed will be 0")
    required = sorted({(v, layer) for c in configs for v, layer in c.items()})
    hashes = {}
    for var, layer in required:
        folder = SDAS / "trained_handles" / f"{var}_L{layer}"
        path = folder / "das.pt"
        if not path.is_file() or not (folder / "metrics.json").is_file():
            raise FileNotFoundError(f"Missing SDAS prerequisite: {folder}; no SDAS retraining")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck.get("signature") != dict(settings, variable=var, layer=layer):
            warn(f"SDAS checkpoint signature mismatch: {path}")
        hashes[var, layer] = data.sha(path)
        del ck
    new_tags = {plan.tag_for(c) for c in configs}
    changed = set()
    for method in METHODS:
        method_dir = ROOT / grid.method_name(method)
        old_count = 0
        for p in method_dir.glob("*/complete.json"):
            if p.parent.name in new_tags:
                continue
            old_count += int(same_file_hashes(p.parent))
            req = p.parent / "request.json"
            if not req.is_file():
                continue
            q = read(req)
            for v, h in q.get("sdas_handles", {}).items():
                k = (v, q.get("config", {}).get(v))
                if k in hashes and hashes[k] != h:
                    changed.add(k)
        if old_count != 84:
            warn(f"{method_dir.name}: found {old_count}/84 old hash-verified configs")
    if changed:
        warn(f"SDAS checkpoint hashes differ from old requests for {sorted(changed)}")
    print(f"[CHECK OK] {len(configs)} new configs, {len(required)} required SDAS handles", flush=True)
    return meta, settings, old, actual_hash


def stamp(path, signature):
    path = Path(path)
    if path.exists():
        try:
            matches = read(path) == signature
        except (OSError, ValueError):
            matches = False
        if not matches:
            warn(f"Signature mismatch: {path}; archiving incompatible derived results")
            request = path.parent / "request.json"
            saved_request = read(request) if path.name == "settings.json" and request.is_file() else None
            archive(path.parent)
            if saved_request is not None:
                save(request, saved_request)
    save(path, signature)


def retry_cache(call, *args):
    try:
        return call(*args)
    except ValueError as exc:
        message = str(exc)
        if "signature" not in message.lower() and "checkpoint mismatch:" not in message.lower():
            raise
        if ": " not in message:
            raise
        path = Path(message.rsplit(": ", 1)[1])
        cache_root = ROOT / "cache_ep10"
        if not path.resolve().is_relative_to(cache_root.resolve()) or not path.exists():
            raise
        warn(message)
        archive(path.parent)
        return call(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args_cli = parser.parse_args()
    configs = configurations()
    meta, settings, old, dataset_hash = preflight(configs)
    if args_cli.check:
        return

    args = SimpleNamespace(
        seed=0, epochs=10, lr=.01, train_batch_size=8, eval_batch_size=16,
        batch_size=16, readout_epochs=50, readout_train_size=1300,
        readout_cal_size=520, recipient_pool_size=1000, init="random",
        cal_selection="min", device="cuda:0", no_recipient=False,
        model=settings["model"], dtype=settings["dtype"], dim=settings["dim"],
        loss=settings["loss"], sdas_if_root=str(SDAS_IF), scope="all",
    )
    revision = old.get("revision") if old.get("model") == args.model else None
    if old.get("model") and old["model"] != args.model:
        warn("Old grid model differs from SDAS model; using SDAS model")
    kwargs = {"revision": revision} if revision else {}
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True, **kwargs)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=getattr(torch, args.dtype), **kwargs
    ).to(args.device).eval()
    model.requires_grad_(False)
    actual_revision = getattr(model.config, "_commit_hash", None) or revision
    if revision and actual_revision != revision:
        warn(f"Loaded model revision {actual_revision} differs from old {revision}")
    code = {m.__name__: data.sha(Path(m.__file__)) for m in (data, sdas, iff, gdas, plan, caching)}
    code["grid"] = data.sha(Path(grid.__file__))
    code["extra76_runner"] = data.sha(Path(__file__))
    if old.get("code") and any(old["code"].get(k) != v for k, v in code.items() if k != "extra76_runner"):
        warn("Source code differs from old grid; recording actual current code identity")
    common = dict(version=1, dataset_sha256=dataset_hash, model=args.model,
                  revision=actual_revision, dtype=args.dtype, seed=args.seed,
                  dim=args.dim, code=code)
    rsig = dict(version=1, dataset_sha256=dataset_hash, seed=0,
                readout_epochs=args.readout_epochs, readout_train_size=args.readout_train_size,
                readout_cal_size=args.readout_cal_size, batch_size=args.batch_size,
                device=args.device, recipient_pool_size=args.recipient_pool_size,
                no_recipient=False)
    train = dict(common, epochs=10, lr=args.lr, train_batch_size=args.train_batch_size,
                 eval_batch_size=args.eval_batch_size, loss=args.loss, init=args.init,
                 cal_selection=args.cal_selection, device=args.device)
    cache_settings = dict(common, training=train, readout=rsig)
    cache_dir = ROOT / "cache_ep10" / plan.key(cache_settings)
    stamp(cache_dir / "settings.json", cache_settings)
    # Scoped to this runner: original modules on disk remain unchanged.
    iff.load_handle = load_sdas
    caching.checked_stamp = stamp
    cache = caching.HandleCache(SDAS, DATASET, cache_dir, settings, model, tok,
                                meta, args, tok.pad_token_id, common, rsig, train)
    new_tags = {plan.tag_for(c) for c in configs}
    print(f"[PLAN] 76 new configs per method; GDAS epochs=10; cache={cache_dir}", flush=True)
    for method in METHODS:
        method_dir = ROOT / grid.method_name(method)
        method_dir.mkdir(parents=True, exist_ok=True)
        for index, c in enumerate(configs, 1):
            tag = plan.tag_for(c)
            out = method_dir / tag
            handles = {v: cache.get_sdas(v, c[v]) for v in plan.VARS}
            request = dict(common, method=grid.method_name(method), config=c,
                           sdas_handles={v: h["sha256"] for v, h in handles.items()},
                           readout=rsig, training=train)
            stamp(out / "request.json", request)
            if caching.complete(out):
                print(f"[RESUME CONFIG] {method} {tag}", flush=True)
                continue
            if method == "SDAS":
                for v in plan.VARS:
                    retry_cache(cache.attach_readout, v, handles[v], True)
            else:
                retry_cache(cache.attach_readout, "AT", handles["AT"], True)
                for v in ("AP", "Q", *plan.OBJECT_VARS):
                    handles[v] = retry_cache(cache.get_trained, v, handles[v], handles, method)
                    retry_cache(cache.attach_readout, v, handles[v])
            manifest = {}
            for v, h in handles.items():
                manifest[v] = dict(layer=c[v], checkpoint=h["path"], checkpoint_sha256=h["sha256"],
                                   readout=h["readout_path"], readout_sha256=h["readout_sha256"])
            stamp(out / "settings.json", dict(request, handles=manifest))
            results, rows = {}, []
            for v in plan.VARS:
                results[v] = {}
                for mode in iff.MODES:
                    if mode == "diagnostic" and v not in ("Q", "AP"):
                        continue
                    metrics = retry_cache(cache.evaluate, v, mode, handles, out / v / mode)
                    results[v][mode] = metrics
                    for name, m in metrics.items():
                        rows.append(dict(config=tag, **c, intervention=v, dataset=mode, metric=name, **m))
            sdas.write_csv(out / "metrics.csv", rows)
            save(out / "metrics.json", results)
            save(out / "complete.json", caching.completion_stamp(out))
            save(ROOT / "cache_stats_ep10.json", cache.stats)
            print(f"[DONE] {method} {index}/76 {tag} {cache.stats}", flush=True)
        rebuild(method_dir, new_tags)


if __name__ == "__main__":
    main()
