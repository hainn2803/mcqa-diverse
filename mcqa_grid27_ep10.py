#!/usr/bin/env python3
"""Extend the existing grid with 27 selected configurations.

Reuse completed 20-epoch/400-cal checkpoints. New GDAS (or missing SDAS)
handles use 10 epochs and 200 calibration pairs. Keep the original dataset,
readout pools, 200-test policy and result directory. Do not run concurrently
with another writer to the same grid.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import torch
import mcqa_dataset_3objects as data
import mcqa_sdas_3objects as sdas
import mcqa_if_3objects as iff
import mcqa_grid_3objects as grid
import mcqa_cache_3objects as caching
import mcqa_plan_3objects as plan

O = [0, 2, 4]
Q = [8]
AP = [10, 12, 14]
AT = [23, 27, 31]
NEW_EPOCHS = 10
NEW_CAL = 200


def cal_rows(rows, var, meta):
    if len(rows) < NEW_CAL:
        raise ValueError(f'Only {len(rows)} calibration pairs for {var}')
    if var != 'Q':
        return rows[:NEW_CAL]
    quota = data.q_transition_quota(NEW_CAL, meta['split_seed'])
    counts = Counter()
    chosen = []
    for p in rows:
        t = data.q_transition(p, meta['layout'])
        if counts[t] < quota[t]:
            chosen.append(p)
            counts[t] += 1
    if len(chosen) != NEW_CAL or any(counts[t] != quota[t] for t in quota):
        raise ValueError('Cannot construct balanced Q calibration subset')
    return chosen


def legacy_identity(dest, common):
    old = json.loads((dest / 'cache' / 'settings.json').read_text())['code']
    changed = [k for k in common['code'] if old.get(k) != common['code'][k]]
    if changed:
        if set(old) != set(common['code']):
            raise ValueError('Training code keys differ from existing cache')
        core = set(changed) - {'mcqa_if_3objects', 'mcqa_cache_3objects', 'grid'}
        if core:
            raise ValueError(f'Training source changed: {core}')
        print(f'[WARN] Evaluator/grid code changed: {changed}; preserving old cache identity', flush=True)
    return dict(common, code=old)


def rebuild_summary(method_dir):
    # Include intact old and new result files; old completion stamps do not
    # contain the new joint-evaluation version, but their metrics are retained.
    rows = []
    for folder in sorted(method_dir.iterdir()):
        if not folder.is_dir():
            continue
        stamp = folder / 'complete.json'
        if not stamp.is_file():
            continue
        record = json.loads(stamp.read_text())
        names = ('metrics.csv', 'metrics.json')
        if not all((folder/n).is_file() and record.get(n) == data.sha(folder/n) for n in names):
            continue
        with (folder/'metrics.csv').open() as f:
            rows.extend(csv.DictReader(f))
    sdas.write_csv(method_dir/'summary.csv', rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', default='data_mcqa_3objects_v4_full_balanced_seed0')
    p.add_argument('--sdas-root', default='results_mcqa_3objects_v4_full_balanced_sdas_seed0')
    p.add_argument('--sdas-if-root', default='results_mcqa_3objects_v4_full_balanced_if_seed0')
    p.add_argument('--output', default='results_mcqa_3objects_grid_test200_seed0')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--plan-only', action='store_true')
    cli = p.parse_args()
    root, dataset, dest = map(Path, (cli.sdas_root, cli.dataset, cli.output))
    settings = json.loads((root/'settings.json').read_text())
    meta = json.loads((dataset/'metadata.json').read_text())
    old = json.loads((dest/'cache'/'settings.json').read_text())
    train = old['training']
    ro = old['readout']
    if settings['dataset_sha256'] != data.sha(dataset/'metadata.json'):
        raise ValueError('SDAS/dataset mismatch')
    if old['dataset_sha256'] != settings['dataset_sha256']:
        raise ValueError('Existing grid/dataset mismatch')
    if train['epochs'] != 20 or settings['epochs'] != 20:
        raise ValueError('Expected the original 20-epoch grid and SDAS root')
    if settings['seed'] != old['seed']:
        raise ValueError('Seed mismatch')
    if train['device'] != cli.device or ro['device'] != cli.device:
        raise ValueError('Device differs from original cache settings')

    args = argparse.Namespace(
        dataset=str(dataset), sdas_root=str(root), sdas_if_root=cli.sdas_if_root,
        output=str(dest), config=None, max_configs=1000, seed=settings['seed'],
        o_layers=O, q_layers=Q, ap_layers=AP, at_layers=AT,
        methods=['SDAS','original'], plan_only=cli.plan_only, device=cli.device,
        init=train['init'], cal_selection=train['cal_selection'],
        epochs=train['epochs'], lr=train['lr'],
        train_batch_size=train['train_batch_size'], eval_batch_size=train['eval_batch_size'],
        batch_size=ro['batch_size'], readout_epochs=ro['readout_epochs'],
        readout_train_size=ro['readout_train_size'], readout_cal_size=ro['readout_cal_size'],
        recipient_pool_size=ro['recipient_pool_size'],
    )
    configs = plan.configs_for(root, None, plan.overrides_for(args))
    assert len(configs) == 27
    print(f'[MIXED GRID] {len(configs)} configs/method; old handles reused; new handles ep={NEW_EPOCHS}, cal={NEW_CAL}', flush=True)
    if cli.plan_only:
        grid.run(args)
        return

    # Normally all 16 required SDAS handles already exist. Train only any
    # missing ones in an explicitly labeled subfolder, not in the 20-epoch root.
    new_root = root / 'mixed_ep10_cal200'
    required = {v: sorted({c[v] for c in configs}) for v in data.VARS}
    missing = {}
    for v, layers in required.items():
        missing[v] = [l for l in layers if not (
            (root/'trained_handles'/f'{v}_L{l}'/'das.pt').is_file()
            and (root/'trained_handles'/f'{v}_L{l}'/'metrics.json').is_file())]
    if any(missing.values()):
        new_root.mkdir(parents=True, exist_ok=True)
        provenance = dict(dataset_sha256=settings['dataset_sha256'], epochs=NEW_EPOCHS, cal_size=NEW_CAL)
        caching.checked_stamp(new_root/'pilot_settings.json', provenance)
        original_read_bank = sdas.read_bank
        def limited_bank(folder, m, split, mode, var):
            rows = original_read_bank(folder, m, split, mode, var)
            if split == 'cal':
                return cal_rows(rows, var, m)
            return rows[:200] if split == 'test' else rows
        sdas.read_bank = limited_bank
        try:
            for v, layers in missing.items():
                if not layers:
                    continue
                sa = argparse.Namespace(**{
                    k: settings[k] for k in ('model','dtype','seed','dim','lr','loss','train_batch_size','eval_batch_size')
                }, dataset=str(dataset), output=str(new_root), device=cli.device,
                    variables=[v], layers=layers, epochs=NEW_EPOCHS, margin=.05)
                sdas.run(sa)
        finally:
            sdas.read_bank = original_read_bank

    original_sdas = caching.HandleCache.get_sdas
    original_train = caching.HandleCache.get_trained
    original_stamp = caching.checked_stamp

    def get_sdas(self, v, l):
        if l not in missing[v]:
            return original_sdas(self, v, l)
        alt_settings = json.loads((new_root/'settings.json').read_text())
        h = iff.load_handle(new_root, v, l, alt_settings, self.model, self.args.device)
        h['path'] = str(new_root/'trained_handles'/f'{v}_L{l}'/'das.pt')
        return h

    def get_trained(self, v, h, handles, method):
        # Reconstruct the exact old cache key and the accurately labeled new key.
        deps = {}
        weights = plan.effective_deps(v, method)
        for d, (wm, wr) in weights.items():
            deps[d] = {'basis_checkpoint': handles[d]['sha256']}
            if wr:
                deps[d]['readout'] = handles[d]['readout_sha256']
        base_sig = dict(self.train_sig, variable=v, layer=h['layer'],
                        active_weights={d:list(w) for d,w in weights.items()},
                        deps=deps, initial_checkpoint=h['sha256'] if self.args.init=='sdas' else None)
        folder = self.cache/'trained_handles'/f'{v}_L{h["layer"]}'
        new_sig = dict(base_sig, epochs=NEW_EPOCHS, cal_size=NEW_CAL,
                       cal_subset='balanced_Q_otherwise_prefix_v1')
        new_path = folder/plan.key(new_sig)/'das.pt'
        old_path = folder/plan.key(base_sig)/'das.pt'
        if old_path.is_file() and not new_path.is_file():
            return original_train(self, v, h, handles, method)
        # Use the normal cache/training function with actual new settings.
        old_sig, old_epochs = self.train_sig, self.args.epochs
        self.train_sig = dict(old_sig, epochs=NEW_EPOCHS, cal_size=NEW_CAL,
                              cal_subset='balanced_Q_otherwise_prefix_v1')
        self.args.epochs = NEW_EPOCHS
        try:
            if not new_path.is_file() and v not in self.banks:
                rows = data.read_bank(self.dataset,self.meta,'train','controlled',v)
                cal = cal_rows(data.read_bank(self.dataset,self.meta,'cal','controlled',v),v,self.meta)
                self.banks[v] = {
                    'train': sdas.prepare(rows,self.tok,self.meta['layout'],self.meta['answer_ids']),
                    'cal': sdas.prepare(cal,self.tok,self.meta['layout'],self.meta['answer_ids']),
                }
                print(f'[NEW CAL] {v}: {len(cal)} pairs', flush=True)
            return original_train(self,v,h,handles,method)
        finally:
            self.train_sig, self.args.epochs = old_sig, old_epochs

    # Preserve original cache and per-config request identity. The actual
    # hyperparameters are encoded in new checkpoint signatures and per-config
    # provenance, rather than silently relabeling them as 20-epoch handles.
    signature_cache = {}
    def checked_stamp(path, sig):
        original_stamp(path, sig)
        # Only per-configuration manifests contain checkpoint dictionaries.
        # Evaluation-cache signatures also use 'handles', but values are lists of hashes.
        if path.name != 'settings.json' or 'config' not in sig or 'method' not in sig:
            return
        if 'handles' not in sig:
            return
        provenance = {}
        for v, h in sig['handles'].items():
            cp = Path(h['checkpoint'])
            if cp not in signature_cache:
                ck = torch.load(cp,map_location='cpu',weights_only=True)
                cs = ck['signature']
                n = cs.get('cal_size')
                if n is None:
                    n = NEW_CAL if new_root in cp.parents else meta['banks'][f'cal/controlled/{v}.jsonl']['n']
                signature_cache[cp] = dict(epochs=cs['epochs'], cal_size=n,
                                            checkpoint=str(cp), sha256=h['checkpoint_sha256'])
            provenance[v] = signature_cache[cp]
        sdas.save_json(path.parent/'training_provenance.json',
                       dict(handles=provenance, test_size=200))

    caching.HandleCache.get_sdas = get_sdas
    caching.HandleCache.get_trained = get_trained
    caching.checked_stamp = checked_stamp
    caching.rebuild_summary = rebuild_summary
    grid.reuse_training_code_identity = legacy_identity
    grid.run(args)


if __name__ == '__main__':
    main()
