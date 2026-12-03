#!/usr/bin/env python3
"""Grouped three-query O-swap evaluation. Run from mcqa-diverse root.

Uses the original renderer, structural equations and IF patch implementation.
No training, readout fitting, or modifications to the original dataset.
"""
import argparse
import csv
import itertools
import json
import random
from pathlib import Path

import torch
import mcqa_dataset_3objects as data
import mcqa_if_3objects as iff


METHODS = {
    'SDAS': 'SDAS',
    'full': 'GDAS_22-2222-222222',
    'original': 'GDAS_22-0022-000022',
    'readout': 'GDAS_02-0202-020202',
}


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def write_csv(path, rows):
    with path.open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def chunks(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i+n]


def make_group(rng, var, partner, meta):
    # O is an identity at a statement SLOT, not a color handle.
    # Swap object names; colors, options and labels remain fixed.
    anchor = int(var[1]) - 1
    group = rng.choice(meta['split_groups']['test'])
    base = data.scene(rng, group)
    source = data.clone(base)
    source['objects'] = data.swap(base['objects'], anchor, partner)
    iv = [f'O{anchor+1}', f'O{partner+1}']
    rows = []
    # Order: anchor object, partner object, untouched object.
    other = next(i for i in range(3) if i not in (anchor, partner))
    for slot in (anchor, partner, other):
        b, s = data.clone(base), data.clone(source)
        b['query'] = s['query'] = base['objects'][slot]
        if not data.pair_in_split({'base': b, 'source': s}, 'test', meta['split_seed']):
            return None
        bv = data.values(b, meta['layout'])
        sv = data.values(s, meta['layout'])
        target = data.values(b, meta['layout'], {v: sv[v] for v in iv})
        assert target == sv  # Only the O identities differ in the input.
        assert (target['Y'] != bv['Y']) == (slot != other)
        rows.append(dict(base=b, source=s, variable=var, intervention=iv,
                         base_values=bv, source_values=sv, targets=target,
                         y_cf=target['Y'], role=('untouched' if slot == other else
                                               'anchor' if slot == anchor else 'partner')))
    return dict(variable=var, anchor_slot=anchor+1, partner_slot=partner+1, pairs=rows)


def encode_group(group, tok, meta):
    encoded = []
    for p in group['pairs']:
        sides = []
        for side in ('base', 'source'):
            ex = data.token_positions(tok, p[side])
            if ex['layout'] != meta['layout']:
                return None
            if data.answer_ids(tok, ex) != meta['answer_ids']:
                raise ValueError('Answer-token IDs differ from original dataset')
            sides.append(ex)
        encoded.extend(sides)
    return encoded


def clean_groups(model, candidates, meta, args, pad):
    examples, expected = [], []
    for group, enc in candidates:
        examples.extend(enc)
        for p in group['pairs']:
            expected.extend([p['base_values']['Y'], p['source_values']['Y']])
    oks = []
    for i in range(0, len(examples), args.batch_size):
        ex = examples[i:i+args.batch_size]
        ys = expected[i:i+args.batch_size]
        logits = data.final_logits(model, ex, pad, args.device)
        ok = iff.y_ok(logits, ys, meta['answer_ids'])
        if meta.get('strict_clean', False):
            target = torch.tensor([meta['answer_ids'][data.LETTERS.index(y)] for y in ys],
                                  device=logits.device)
            ok &= logits.argmax(-1) == target
        oks.extend(ok.cpu().tolist())
    return [all(oks[i:i+6]) for i in range(0, len(oks), 6)]


@torch.no_grad()
def build_bank(model, tok, meta, args, pad):
    rng = random.Random(args.bank_seed)
    groups = []
    # Reject reuse of a scene (including reversed base/source) across anchors.
    seen = set()
    stats = {}
    for var in data.OBJECT_VARS:
        anchor = int(var[1]) - 1
        partners = [i for i in range(3) if i != anchor]
        for j, partner in enumerate(partners):
            quota = args.n_scenes // 2 + int(j < args.n_scenes % 2)
            accepted = attempts = checked = clean_rejected = 0
            while accepted < quota:
                candidates = []
                while len(candidates) < min(args.group_batch, quota-accepted):
                    attempts += 1
                    if attempts > args.max_attempts:
                        raise RuntimeError(f'{var}/{partner+1}: insufficient groups ({accepted}/{quota})')
                    g = make_group(rng, var, partner, meta)
                    if g is None:
                        continue
                    # One group contains all queries; canonicalize the two scenes.
                    scenes = []
                    for side in ('base', 'source'):
                        scene = data.clone(g['pairs'][0][side])
                        scene['query'] = None
                        scenes.append(json.dumps(scene, sort_keys=True))
                    key = tuple(sorted(scenes))
                    if key in seen:
                        continue
                    seen.add(key)
                    enc = encode_group(g, tok, meta)
                    if enc is not None:
                        candidates.append((g, enc))
                ok = clean_groups(model, candidates, meta, args, pad)
                checked += len(ok)
                for (g, _), is_clean in zip(candidates, ok):
                    if not is_clean:
                        clean_rejected += 1
                        continue
                    g['scene_id'] = f'{var}/{partner+1}/{accepted}'
                    groups.append(g)
                    accepted += 1
                if accepted == quota:
                    break
            stats[f'{var}/partner{partner+1}'] = dict(attempts=attempts, checked=checked,
                                                     accepted=accepted, clean_rejected=clean_rejected)
            print('[BANK]', var, 'partner', partner+1, stats[f'{var}/partner{partner+1}'], flush=True)
    return groups, stats


def config_dict(o, q, ap, at):
    c = {v: o for v in data.OBJECT_VARS}
    c.update(Q=q, AP=ap, AT=at)
    return c


def config_tag(c):
    return '_'.join(f"{v.removesuffix('_swap')}L{c[v]}" for v in data.VARS)


def read_handle(path, var, layer, meta, dataset_hash, seed, model, device,
                expected_sha=None, require_full=False):
    path = Path(path)
    actual_sha = data.sha(path)
    if expected_sha is not None and expected_sha != actual_sha:
        raise ValueError(f'Checkpoint hash mismatch: {path}')
    ck = torch.load(path, map_location='cpu', weights_only=True)
    sig = ck['signature']
    for key, expected in [('variable', var), ('layer', layer), ('dataset_sha256', dataset_hash),
                          ('seed', seed), ('model', meta['model']), ('dtype', meta['dtype'])]:
        if sig.get(key) != expected:
            raise ValueError(f'{path}: mismatch for {key}: {sig.get(key)} vs {expected}')
    revision = sig.get('revision')
    if revision and revision != getattr(model.config, '_commit_hash', None):
        print(f'[WARNING] Model revision mismatch: {path}', flush=True)
    if require_full and sig.get('active_weights') != {d: [2, 2] for d in ('Q','AP','AT')}:
        raise ValueError(f'Not a full GDAS O checkpoint: {path}')
    basis = ck['basis']
    if tuple(basis.shape) != (model.config.hidden_size, sig['dim']):
        raise ValueError(f'Bad basis shape: {path}: {tuple(basis.shape)}')
    return dict(layer=layer, basis=basis.float().to(device), sha256=actual_sha, path=str(path))


def get_handles(method, config, args, meta, dataset_hash, model):
    folder = args.grid_root / METHODS[method] / config_tag(config)
    stamp = folder / 'settings.json'
    if stamp.is_file():
        settings = json.loads(stamp.read_text())
        if (settings['config'] != config or settings['method'] != METHODS[method] or
                settings['dataset_sha256'] != dataset_hash or settings['seed'] != args.seed):
            raise ValueError(f'Configuration mismatch: {stamp}')
        manifest = settings['handles']
        handles = {}
        for var in data.OBJECT_VARS:
            m = manifest[var]
            if m['layer'] != config[var]:
                raise ValueError(f'Layer mismatch: {stamp} {var}')
            handles[var] = read_handle(m['checkpoint'], var, config[var], meta,
                                      dataset_hash, args.seed, model, args.device,
                                      m['checkpoint_sha256'], method == 'full')
        return handles
    if method == 'SDAS' and args.sdas_root:
        settings = json.loads((args.sdas_root/'settings.json').read_text())
        handles = {}
        for var in data.OBJECT_VARS:
            h = iff.load_handle(args.sdas_root, var, config[var], settings, model, args.device)
            p = args.sdas_root/'trained_handles'/f'{var}_L{config[var]}'/'das.pt'
            handles[var] = read_handle(p, var, config[var], meta, dataset_hash,
                                      args.seed, model, args.device, h['sha256'])
        return handles
    raise FileNotFoundError(f'No configuration manifest: {stamp}')


@torch.no_grad()
def evaluate(model, tok, meta, groups, handles, args, pad, cache):
    rows = []
    ids = meta['answer_ids']
    for var in data.OBJECT_VARS:
        # SDAS handles repeat across AP/AT choices. Reuse exactly identical results.
        h = handles[var]
        cache_key = (var, h['sha256'])
        if cache_key in cache:
            rows.extend(cache[cache_key])
            continue
        selected = [g for g in groups if g['variable'] == var]
        flat = [(g['scene_id'], p) for g in selected for p in g['pairs']]
        var_rows = []
        for batch in chunks(flat, args.batch_size):
            pairs = [p for _, p in batch]
            b = [iff.encode(tok, p['base'], meta) for p in pairs]
            s = [iff.encode(tok, p['source'], meta) for p in pairs]
            hs = {var: h}
            _, src = iff.forward(model, s, hs, (var,), {}, args.device, pad, pairs)
            logits, _ = iff.forward(model, b, hs, (), {var: src[var]}, args.device, pad, pairs)
            pred = logits[:, ids].argmax(-1).cpu().tolist()
            raw = logits.argmax(-1).cpu().tolist()
            for (scene_id, p), pred_i, raw_i in zip(batch, pred, raw):
                expected = p['y_cf']
                var_rows.append(dict(scene_id=scene_id, variable=var, role=p['role'],
                                     query=p['base']['query'], swap_slots=','.join(p['intervention']),
                                     base_answer=p['base_values']['Y'], expected=expected,
                                     prediction=data.LETTERS[pred_i], correct=int(data.LETTERS[pred_i]==expected),
                                     raw_correct=int(raw_i==ids[data.LETTERS.index(expected)])))
        cache[cache_key] = var_rows
        rows.extend(var_rows)
    return rows


def summarize(rows):
    grouped = {}
    for r in rows:
        grouped.setdefault(r['scene_id'], {})[r['role']] = r
    scenes = []
    for scene_id, group in grouped.items():
        assert set(group) == {'anchor', 'partner', 'untouched'}
        a, b, c = (group[k] for k in ('anchor', 'partner', 'untouched'))
        scenes.append(dict(scene_id=scene_id, variable=a['variable'], swap_slots=a['swap_slots'],
                           anchor_correct=a['correct'], partner_correct=b['correct'],
                           untouched_correct=c['correct'],
                           both_swapped_correct=a['correct']*b['correct'],
                           joint_correct=a['correct']*b['correct']*c['correct'],
                           raw_joint_correct=a['raw_correct']*b['raw_correct']*c['raw_correct']))
    metrics = []
    for var in (*data.OBJECT_VARS, 'ALL'):
        subset = [s for s in scenes if var == 'ALL' or s['variable'] == var]
        n = len(subset)
        total = lambda name: sum(s[name] for s in subset)
        joint = total('joint_correct')
        sensitivity = (total('anchor_correct') + total('partner_correct')) / (2*n)
        invariance = total('untouched_correct') / n
        assert joint/n <= min(sensitivity, invariance) + 1e-12
        metrics.append(dict(variable=var, n_scenes=n, n_interventions=3*n,
                            sensitivity=sensitivity, invariance=invariance,
                            both_swapped_accuracy=total('both_swapped_correct')/n,
                            joint_correct=joint, joint_accuracy=joint/n,
                            raw_joint_accuracy=total('raw_joint_correct')/n))
    return scenes, metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--grid-root', type=Path, required=True)
    p.add_argument('--sdas-root', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--methods', nargs='+', choices=METHODS, default=['SDAS','full'])
    p.add_argument('--o-layers', nargs='+', type=int, default=[2])
    p.add_argument('--q-layers', nargs='+', type=int, default=[8])
    p.add_argument('--ap-layers', nargs='+', type=int, default=[11])
    p.add_argument('--at-layers', nargs='+', type=int, default=[26])
    p.add_argument('--seed', type=int, default=0, help='Checkpoint training seed')
    p.add_argument('--bank-seed', type=int, default=2026, help='Fixed independent test-bank seed')
    p.add_argument('--n-scenes', type=int, default=200, help='Scenes PER O handle (half per partner)')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--group-batch', type=int, default=16)
    p.add_argument('--max-attempts', type=int, default=10_000_000, help='Candidate limit per swap direction')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.n_scenes < 2 or min(args.batch_size, args.group_batch, args.max_attempts) < 1:
        p.error('Need at least 2 scenes per handle and positive batch sizes')
    config_list = []
    for o,q,ap,at in itertools.product(args.o_layers,args.q_layers,args.ap_layers,args.at_layers):
        if not 0 <= o < q < ap < at:
            p.error(f'Invalid layers: {o,q,ap,at}')
        config_list.append(config_dict(o,q,ap,at))
    metadata = args.dataset/'metadata.json'
    meta = json.loads(metadata.read_text())
    dataset_hash = data.sha(metadata)
    if meta['schema'] != data.SCHEMA or meta['split_policy'] != 'full_prompt_sha256_v1':
        raise ValueError('Expected current 3-object dataset with prompt-hash splits')
    if args.output.resolve() in (args.dataset.resolve(), args.grid_root.resolve()):
        raise ValueError('Use a separate output directory')
    # Fail early instead of silently evaluating the wrong or incomplete GDAS method.
    for c in config_list:
        for method in args.methods:
            stamp = args.grid_root/METHODS[method]/config_tag(c)/'settings.json'
            if not stamp.exists() and not (method == 'SDAS' and args.sdas_root):
                raise FileNotFoundError(stamp)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(meta['model'], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad = tok.pad_token_id
    model = AutoModelForCausalLM.from_pretrained(meta['model'], torch_dtype=getattr(torch,meta['dtype'])).to(args.device).eval()
    model.requires_grad_(False)
    args.output.mkdir(parents=True, exist_ok=True)
    bank_path = args.output/'joint_test_bank.json'
    bank_sig = dict(version=1, dataset_sha256=dataset_hash, bank_seed=args.bank_seed,
                    n_scenes_per_handle=args.n_scenes, model=meta['model'],
                    revision=getattr(model.config,'_commit_hash',None), strict_clean=meta.get('strict_clean',False))
    if bank_path.exists():
        bank = json.loads(bank_path.read_text())
        if bank['signature'] != bank_sig:
            raise ValueError('Existing joint bank has different settings; choose a new output folder')
        groups = bank['groups']
        print('[REUSE BANK]', len(groups), flush=True)
    else:
        groups, stats = build_bank(model, tok, meta, args, pad)
        save_json(bank_path, dict(signature=bank_sig, generation_stats=stats, groups=groups))
    assert len(groups) == 3*args.n_scenes
    bank_hash = data.sha(bank_path)
    cache, summary = {}, []
    for c in config_list:
        tag = config_tag(c)
        for method in args.methods:
            handles = get_handles(method,c,args,meta,dataset_hash,model)
            out = args.output/METHODS[method]/tag
            out.mkdir(parents=True, exist_ok=True)
            sig = dict(bank_sha256=bank_hash, config=c, method=METHODS[method], seed=args.seed,
                       checkpoints={v: dict(path=h['path'],sha256=h['sha256']) for v,h in handles.items()})
            stamp = out/'settings.json'
            if stamp.exists() and json.loads(stamp.read_text()) != sig:
                raise ValueError(f'Existing evaluation settings differ: {out}')
            save_json(stamp,sig)
            rows = evaluate(model,tok,meta,groups,handles,args,pad,cache)
            scenes, metrics = summarize(rows)
            write_csv(out/'predictions.csv',rows)
            write_csv(out/'scene_results.csv',scenes)
            save_json(out/'metrics.json',metrics)
            for m in metrics:
                summary.append(dict(method=METHODS[method],config=tag,seed=args.seed,
                                    O=c[data.OBJECT_VARS[0]],Q=c['Q'],AP=c['AP'],AT=c['AT'],**m))
                print('[RESULT]', method, tag, m['variable'], 'joint=',m['joint_accuracy'],
                      'sensitivity=',m['sensitivity'],'invariance=',m['invariance'],flush=True)
            write_csv(args.output/'summary.csv',summary)
            del handles
    print('Results:',args.output/'summary.csv',flush=True)


if __name__ == '__main__':
    main()
