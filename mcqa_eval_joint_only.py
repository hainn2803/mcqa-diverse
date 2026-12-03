#!/usr/bin/env python3
"""Frozen-handle downstream joint replay/restoration for MCQA 3 objects.
Run from repository root. Never trains or changes original grid files.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import mcqa_dataset_3objects as data
import mcqa_if_3objects as iff
import mcqa_sdas_3objects as sdas

CHAIN = ('Q', 'AP', 'AT')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def checked_file(path, expected, verified):
    path = Path(path).resolve()
    if path not in verified:
        if not path.is_file():
            raise FileNotFoundError(path)
        verified[path] = digest(path)
    require(verified[path] == expected, f'Hash mismatch: {path}')
    return path


def downstream(d):
    return CHAIN[CHAIN.index(d):]


def score_pass(counts, logits, states, chain, handles, batch, field, mediator, kind, meta, device):
    """Every correctness flag comes from THIS forward pass."""
    y_name = f'Y_via_{mediator}_replay' if kind == 'replay' else f'Y_restored_via_{mediator}'
    y = iff.y_ok(logits, [p[field]['Y'] for p in batch], meta['answer_ids'])
    counts.add(y_name, y)
    joint = y.clone()
    for v in chain:
        ok, _ = iff.readout_ok(states[v], handles[v], v, batch, field, meta['layout'], device)
        counts.add(f'{v}_via_{mediator}_{kind}', ok)
        joint &= ok
    suffix = f'via_{mediator}_replay' if kind == 'replay' else f'restored_via_{mediator}'
    counts.add('Joint_' + '_'.join((*chain, 'Y')) + '_' + suffix, joint)


@torch.no_grad()
def evaluate(model, encoded, rows, var, handles, meta, device, pad, batch_size):
    counts = iff.Counts()
    desc = iff.DESC[var]
    for ix in sdas.batches(len(rows), batch_size):
        batch = [rows[i] for i in ix]
        b = [encoded[i][0] for i in ix]
        s = [encoded[i][1] for i in ix]
        # Three shared forwards for every mediator. Source O uses pair-specific slots.
        _, clean = iff.forward(model, b, handles, desc, {}, device, pad, batch)
        _, src = iff.forward(model, s, handles, (var,), {}, device, pad, batch)
        direct, generated = iff.forward(model, b, handles, desc, {var: src[var]}, device, pad, batch)
        counts.add('direct_iia', iff.y_ok(direct, [p['targets']['Y'] for p in batch], meta['answer_ids']))
        for d in desc:
            chain = downstream(d)
            # Replay: clean base + induced mediator; all targets are counterfactual.
            # Restore: upstream patch stays, mediator is restored to clean base.
            # Verify downstream restoration targets from the SCM, not a guess.
            for p in batch:
                overrides = {v: p['source_values'][v] for v in p['intervention']}
                overrides[d] = p['base_values'][d]
                restored = data.values(p['base'], meta['layout'], overrides)
                for v in (*chain, 'Y'):
                    require(restored[v] == p['base_values'][v], f'Non-base restoration target: {p["pair_id"]} {d} {v}')
            logits, states = iff.forward(model, b, handles, chain, {d: generated[d]}, device, pad, batch)
            score_pass(counts, logits, states, chain, handles, batch, 'targets', d, 'replay', meta, device)
            logits, states = iff.forward(model, b, handles, chain, {var: src[var], d: clean[d]}, device, pad, batch)
            score_pass(counts, logits, states, chain, handles, batch, 'base_values', d, 'restored', meta, device)
    result = counts.result()
    for d in desc:
        chain = downstream(d)
        for kind in ('replay', 'restored'):
            suffix = f'via_{d}_replay' if kind == 'replay' else f'restored_via_{d}'
            joint = result['Joint_' + '_'.join((*chain, 'Y')) + '_' + suffix]
            names = [f'{v}_via_{d}_{kind}' for v in chain]
            names.append(f'Y_via_{d}_replay' if kind == 'replay' else f'Y_restored_via_{d}')
            for name in names:
                require(joint['n'] == result[name]['n'] == len(rows), f'Wrong denominator: {name}')
                require(joint['correct'] <= result[name]['correct'], f'Invalid joint: {name}')
    return result


def load_handles(manifest, variables, device, verified, cpu_cache):
    handles = {}
    for v in variables:
        h = manifest['handles'][v]
        cp = checked_file(h['checkpoint'], h['checkpoint_sha256'], verified)
        rp = checked_file(h['readout'], h['readout_sha256'], verified)
        if cp not in cpu_cache:
            cpu_cache[cp] = torch.load(cp, map_location='cpu', weights_only=True)
        if rp not in cpu_cache:
            cpu_cache[rp] = torch.load(rp, map_location='cpu', weights_only=True)
        ck, ro = cpu_cache[cp], cpu_cache[rp]
        require(ck['signature']['layer'] == h['layer'] == manifest['config'][v], f'Wrong layer: {cp}')
        require(ck['signature']['variable'] == v, f'Wrong variable: {cp}')
        require(ro['signature']['checkpoint_sha256'] == h['checkpoint_sha256'], f'Readout mismatch: {rp}')
        handles[v] = {'layer': h['layer'], 'basis': ck['basis'].float().to(device),
                      'readout': {'W': ro['W'].to(device), 'b': ro['b'].to(device)}}
    return handles


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, type=Path)
    p.add_argument('--grid-root', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--methods', nargs='+', default=['SDAS', 'GDAS_22-0022-000022'])
    p.add_argument('--o-layer', type=int, default=3)
    p.add_argument('--interventions', nargs='+', choices=[*data.OBJECT_VARS, 'Q', 'AP'], default=list(data.OBJECT_VARS))
    p.add_argument('--modes', nargs='+', choices=iff.MODES, default=['controlled', 'sensitive'])
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--test-size', type=int, default=200)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--max-configs', type=int, help='Limit per method for smoke test')
    p.add_argument('--plan-only', action='store_true')
    args = p.parse_args()
    require(args.batch_size > 0 and args.test_size > 0, 'Counts must be positive')
    require(args.max_configs is None or args.max_configs > 0, 'max-configs must be positive')
    grid = args.grid_root.resolve(); output = args.output.resolve()
    require(output != grid and not output.is_relative_to(grid) and not grid.is_relative_to(output), 'Use separate output outside grid root')
    require(output != args.dataset.resolve() and not output.is_relative_to(args.dataset.resolve()), 'Output must not be in dataset')
    meta = json.loads((args.dataset / 'metadata.json').read_text())
    ds_hash = digest(args.dataset / 'metadata.json')
    selected = []
    for method in args.methods:
        found = []
        for f in sorted((grid / method).glob('*/settings.json')):
            m = json.loads(f.read_text())
            if 'handles' not in m or 'config' not in m:
                continue
            if not all(m['config'][v] == args.o_layer for v in data.OBJECT_VARS):
                continue
            complete = f.parent / 'complete.json'
            if not complete.is_file():
                continue
            stamp = json.loads(complete.read_text())
            for name in ('metrics.csv', 'metrics.json'):
                require(digest(f.parent / name) == stamp[name], f'Invalid original result: {f.parent}')
            require(m['method'] == method and m['dataset_sha256'] == ds_hash, f'Wrong manifest: {f}')
            require(m['model'] == meta['model'] and m['dtype'] == meta['dtype'], f'Model mismatch: {f}')
            require(iff.ordered(m['config']), f'Invalid layer order: {f}')
            found.append((method, f.parent.name, f, m))
        require(bool(found), f'No completed configs for {method}, O L{args.o_layer}')
        if args.max_configs:
            found = found[:args.max_configs]
        selected.extend(found)
        print(f'[PLAN] {method}: {len(found)} configs', flush=True)
    tags = {method: {tag for meth, tag, _, _ in selected if meth == method} for method in args.methods}
    require(all(t == next(iter(tags.values())) for t in tags.values()), 'Methods have different config sets; run separately or complete grid')
    # Preflight checkpoint/readout files and exact code versions before loading model.
    verified = {}; code = {mod.__name__: digest(mod.__file__) for mod in (data, iff, sdas)}
    own_hash = digest(__file__)
    for _, _, f, m in selected:
        for module, sha in code.items():
            require(m['code'][module] == sha, f'Source hash mismatch for {module}; use original grid source: {f}')
        for v in set(args.interventions).union(CHAIN):
            h = m['handles'][v]
            checked_file(h['checkpoint'], h['checkpoint_sha256'], verified)
            checked_file(h['readout'], h['readout_sha256'], verified)
    revisions = {m['revision'] for _, _, _, m in selected}
    require(len(revisions) == 1, 'Different model revisions')
    print(f'[PLAN] {len(selected)} configs; {len(verified)} verified files; {args.test_size} pairs/bank; no training', flush=True)
    if args.plan_only:
        return
    from transformers import AutoTokenizer, AutoModelForCausalLM
    revision = next(iter(revisions))
    tok = AutoTokenizer.from_pretrained(meta['model'], use_fast=True, revision=revision)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(meta['model'], torch_dtype=getattr(torch, meta['dtype']), revision=revision).to(args.device).eval()
    model.requires_grad_(False)
    banks = {}
    for v in args.interventions:
        for mode in args.modes:
            rows = data.read_bank(args.dataset, meta, 'test', mode, v)[:args.test_size]
            require(len(rows) == args.test_size, f'Insufficient pairs: {v}/{mode}')
            encoded = [(iff.encode(tok, r['base'], meta), iff.encode(tok, r['source'], meta)) for r in rows]
            banks[v, mode] = (rows, encoded)
    output.mkdir(parents=True, exist_ok=True)
    # Bound CPU checkpoint cache to one config to avoid growing memory use.
    all_rows = []
    for method, tag, source, manifest in selected:
        folder = output / method / tag
        folder.mkdir(parents=True, exist_ok=True)
        original = json.loads((source.parent / 'metrics.json').read_text())
        signature = dict(version=1, evaluator_sha256=own_hash, source_manifest_sha256=digest(source),
                         dataset_sha256=ds_hash, test_size=args.test_size, batch_size=args.batch_size,
                         device=args.device, interventions=args.interventions, modes=args.modes)
        stamp = folder / 'settings.json'
        if stamp.exists():
            require(json.loads(stamp.read_text()) == signature, f'Output signature mismatch: {folder}; choose fresh output')
        else:
            sdas.save_json(stamp, signature)
        handles = load_handles(manifest, set(args.interventions).union(CHAIN), args.device, verified, {})
        result = {}; config_rows = []
        for v in args.interventions:
            result[v] = {}
            for mode in args.modes:
                rows, encoded = banks[v, mode]
                path = folder / v / mode / 'metrics.json'
                if path.exists():
                    metrics = json.loads(path.read_text())
                    print(f'[RESUME] {method} {tag} {v} {mode}', flush=True)
                else:
                    metrics = evaluate(model, encoded, rows, v, handles, meta, args.device, tok.pad_token_id, args.batch_size)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    sdas.save_json(path, metrics)
                # Compare Y-only scores with original evaluator when denominators match.
                for name, score in metrics.items():
                    old = original[v][mode].get(name)
                    if name.startswith('Y_') or name == 'direct_iia':
                        if old and old['n'] == score['n'] and old['correct'] != score['correct']:
                            print(f'[WARN original mismatch] {method} {tag} {v}/{mode} {name}: {old["correct"]} -> {score["correct"]}', flush=True)
                    config_rows.append(dict(method=method, config=tag, **manifest['config'], intervention=v, dataset=mode, metric=name, **score))
                result[v][mode] = metrics
                print(f'[DONE] {method} {tag} {v}/{mode}', flush=True)
        sdas.save_json(folder / 'metrics.json', result)
        sdas.write_csv(folder / 'metrics.csv', config_rows)
        all_rows.extend(config_rows)
        sdas.write_csv(output / 'summary.csv', all_rows)
        del handles
    print(f'[FINISHED] {output}', flush=True)


if __name__ == '__main__':
    main()
