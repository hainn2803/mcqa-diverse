#!/usr/bin/env python3
"""Run the 27-config, 10-epoch MCQA pilot using subsets of existing banks.

Run from the repository root with the desired Python environment.
Never changes the source dataset or previous SDAS/grid result folders.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys

import mcqa_dataset_3objects as data

O_LAYERS = (0, 2, 4)
Q_LAYERS = (8,)
AP_LAYERS = (10, 12, 14)
AT_LAYERS = (23, 27, 31)
N_TRAIN = 800
N_CAL = 200
N_TEST = 200
EPOCHS = 10


def select_rows(rows, split, mode, var, meta):
    if split == 'train':
        if len(rows) != N_TRAIN:
            raise ValueError(f'Expected {N_TRAIN} training pairs: {mode}/{var}, found {len(rows)}')
        return rows
    n = N_CAL if split == 'cal' else N_TEST
    if len(rows) < n:
        raise ValueError(f'Insufficient pairs: {split}/{mode}/{var}: {len(rows)} < {n}')
    if var != 'Q' or mode != 'controlled':
        return rows[:n]
    # Keep the existing order within each Q transition, but enforce the
    # exact 200-pair transition quota expected by read_bank.
    quota = data.q_transition_quota(n, meta['split_seed'])
    counts = Counter()
    subset = []
    for row in rows:
        t = data.q_transition(row, meta['layout'])
        if counts[t] < quota[t]:
            subset.append(row)
            counts[t] += 1
    if len(subset) != n or any(counts[t] != quota[t] for t in quota):
        raise ValueError(f'Cannot satisfy Q transition quotas: {split}: {counts}')
    return subset


def make_subset(source, dest):
    source_meta = source / 'metadata.json'
    original = json.loads(source_meta.read_text())
    provenance = dict(source_metadata_sha256=data.sha(source_meta),
                      train_size=N_TRAIN, cal_size=N_CAL, test_size=N_TEST,
                      policy='prefix_except_Q_controlled_balanced_prefix_v1')
    if source.resolve() == dest.resolve():
        raise ValueError('Subset must use a different directory')
    if dest.exists():
        stamp = dest / 'metadata.json'
        if not stamp.is_file():
            raise ValueError(f'Incomplete subset directory: {dest}')
        meta = json.loads(stamp.read_text())
        if meta.get('subset') != provenance:
            raise ValueError(f'Subset provenance mismatch: {dest}')
        for split, mode in data.BANKS:
            for var in data.bank_vars(mode):
                old = data.read_bank(source, original, split, mode, var)
                new = data.read_bank(dest, meta, split, mode, var)
                expected = select_rows(old, split, mode, var, original)
                if new != expected:
                    raise ValueError(f'Existing subset differs: {split}/{mode}/{var}')
        print(f'[REUSE DATASET] {dest}', flush=True)
        return meta
    tmp = dest.with_name(dest.name + '.building')
    if tmp.exists():
        raise ValueError(f'Incomplete build exists: {tmp}; inspect/remove it first')
    tmp.mkdir(parents=True)
    meta = dict(original, banks={}, subset=provenance)
    for split, mode in data.BANKS:
        for var in data.bank_vars(mode):
            path = data.bank_path(source, split, mode, var)
            rows = data.read_bank(source, original, split, mode, var)
            selected = select_rows(rows, split, mode, var, original)
            out = data.bank_path(tmp, split, mode, var)
            out.parent.mkdir(parents=True, exist_ok=True)
            key = str(path.relative_to(source))
            if split == 'train':
                shutil.copyfile(path, out)
                meta['banks'][key] = dict(original['banks'][key])
                continue
            with out.open('w') as f:
                for row in selected:
                    f.write(json.dumps(row) + '\n')
            n = len(selected)
            changed = sum(p['y_cf'] != p['base_values']['Y'] for p in selected)
            info = dict(
                n=n, sha256=data.sha(out),
                source_bank_sha256=original['banks'][key]['sha256'],
                cf_changed_n=changed, cf_unchanged_n=n-changed,
                variable_change_counts=dict(Counter(v for p in selected for v in p['changed'])),
                label_overlap_hist=dict(Counter(len(set(p['base']['labels']) & set(p['source']['labels'])) for p in selected)),
                identity_shortcut_agreement=sum(p['y_identity']==p['y_cf'] for p in selected)/n,
                color_shortcut_agreement=sum(p['y_color']==p['y_cf'] for p in selected)/n,
                option_content_shortcut_agreement=sum(p['y_option_content']==p['y_cf'] for p in selected)/n,
            )
            if var == 'Q' and mode == 'controlled':
                quota = data.q_transition_quota(n, original['split_seed'])
                counts = Counter(data.q_transition(p, original['layout']) for p in selected)
                info['q_transition_quota'] = quota
                info['q_transition_counts'] = {t: counts[t] for t in quota}
            meta['banks'][key] = info
            print(f'[SUBSET] {split}/{mode}/{var}: {n}/{len(rows)}', flush=True)
    (tmp / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    for split, mode in data.BANKS:
        for var in data.bank_vars(mode):
            data.read_bank(tmp, meta, split, mode, var)
    tmp.rename(dest)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dataset', default='data_mcqa_3objects_v4_full_balanced_seed0')
    p.add_argument('--dataset', default='data_mcqa_3objects_delta_train800_cal200_test200_seed0')
    p.add_argument('--sdas-root', default='results_mcqa_3objects_delta_sdas_ep10_train800_cal200_test200_seed0')
    p.add_argument('--output', default='results_mcqa_3objects_delta_grid27_ep10_train800_cal200_test200_seed0')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--method', choices=['SDAS','original','readout','full'], required=True)
    args = p.parse_args()
    source, dataset, sdas_root, output = map(Path, (args.source_dataset, args.dataset, args.sdas_root, args.output))
    if len({x.resolve() for x in (source, dataset, sdas_root, output)}) != 4:
        raise ValueError('Source, subset, SDAS and grid directories must be distinct')
    if args.method == 'SDAS':
        meta = make_subset(source, dataset)
    else:
        if not (dataset/'metadata.json').is_file():
            raise ValueError('Run the SDAS job first')
        meta = make_subset(source, dataset)
    seed = int(meta['seed'])
    here = Path(__file__).resolve().parent

    def run(script, argv):
        subprocess.run([sys.executable, str(here / script), *map(str, argv)], check=True)

    groups = [
        (('Q',), Q_LAYERS),
        (('AT',), AT_LAYERS),
        (('AP',), AP_LAYERS),
        (data.OBJECT_VARS, O_LAYERS),
    ]
    # Explicit SDAS training here is essential: ensure_sdas otherwise defaults
    # to 20 epochs when no existing SDAS settings file is present.
    for variables, layers in groups:
        pending = [v for v in variables if any(
            not (sdas_root / 'trained_handles' / f'{v}_L{l}' / 'das.pt').is_file()
            or not (sdas_root / 'trained_handles' / f'{v}_L{l}' / 'metrics.json').is_file()
            for l in layers)]
        if not pending:
            continue
        if args.method != 'SDAS':
            raise ValueError(f'Missing SDAS baseline handles: {pending}, {layers}')
        run('mcqa_sdas_3objects.py', [
            '--dataset', dataset, '--output', sdas_root,
            '--model', meta['model'], '--dtype', meta['dtype'],
            '--device', args.device, '--seed', seed,
            '--variables', *pending, '--layers', *layers,
            '--dim', 128, '--epochs', EPOCHS, '--lr', .01,
            '--loss', 'full_vocab', '--train-batch-size', 8, '--eval-batch-size', 16,
        ])
    settings = json.loads((sdas_root / 'settings.json').read_text())
    if settings['epochs'] != EPOCHS or settings['dataset_sha256'] != data.sha(dataset / 'metadata.json'):
        raise ValueError('Wrong SDAS epoch count or dataset signature')
    run('mcqa_grid_3objects.py', [
        '--dataset', dataset, '--sdas-root', sdas_root, '--output', output,
        '--seed', seed, '--device', args.device,
        '--o-layers', *O_LAYERS, '--q-layers', *Q_LAYERS,
        '--ap-layers', *AP_LAYERS, '--at-layers', *AT_LAYERS,
        '--methods', args.method, '--epochs', EPOCHS,
        '--init', 'random', '--cal-selection', 'min', '--lr', .01,
        '--train-batch-size', 8, '--eval-batch-size', 16,
        '--batch-size', 16, '--readout-epochs', 50,
        '--readout-train-size', 1300, '--readout-cal-size', 520,
        '--recipient-pool-size', 1000,
    ])


if __name__ == '__main__':
    main()
