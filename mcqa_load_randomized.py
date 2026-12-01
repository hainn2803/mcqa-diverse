"""Build clean-filtered train/cal/test and shared factual readout banks."""
import hashlib
import json
from pathlib import Path
import random
import torch

from mcqa_generation import VARS, scene, scm, unpack, load_generated_dataset
from mcqa_neural_net import encode
from mcqa_utils import batches, stable_seed, save_json

class Bank:
    def __init__(self,engine,pairs):
        self.pairs=pairs
        enc=engine.encode_pairs(pairs)
        self.base=[x[0] for x in enc]; self.source=[x[1] for x in enc]
        self.base_values={v:torch.tensor([p['base_values'][v] for p in pairs]) for v in VARS+('Y',)}
        self.source_values={v:torch.tensor([p['source_values'][v] for p in pairs]) for v in VARS+('Y',)}
        self.targets={u:{v:torch.tensor([p['targets'][u][v] for p in pairs]) for v in VARS+('Y',)} for u in VARS}
    def __len__(self): return len(self.pairs)


@torch.no_grad()
def predict_correct(engine, pairs, batch_size):
    encoded = engine.encode_pairs(pairs)
    base_y = torch.tensor([p['base_values']['Y'] for p in pairs], device=engine.device)
    source_y = torch.tensor([p['source_values']['Y'] for p in pairs], device=engine.device)
    kept = []
    for ix in batches(len(pairs), batch_size):
        base_logits, _ = engine.forward([encoded[i][0] for i in ix])
        source_logits, _ = engine.forward([encoded[i][1] for i in ix])
        correct = engine.correct(base_logits, base_y[ix]) & engine.correct(source_logits, source_y[ix])
        for i, ok in zip(ix, correct.cpu().tolist()):
            if ok:
                kept.append(pairs[i])
    return kept


def dataset_stamp(args, split):
    filename = 'validation' if split == 'cal' else split
    path = Path(args.data_path) / (filename + '.jsonl')
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def make_bank(engine, args, split, var, mode, n):
    from mcqa_generation import PAIR_TYPES
    stamp = dict(model=args.model, dtype=args.dtype, output_space=args.output_space,
                 seed=args.seed, split=split, var=var, mode=mode, size=n,
                 clean_filter=args.clean_filter, dataset=dataset_stamp(args, split))
    digest = hashlib.sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest()[:16]
    path = Path(args.root) / 'banks' / f'{split}_{var}_{mode}_{digest}.json'
    if path.exists():
        return Bank(engine, json.loads(path.read_text())['pairs'])
    all_pairs = load_generated_dataset(args.data_path, split)
    if mode == 'controlled':
        pair_types = [var + '_only']
    elif mode == 'mixed':
        pair_types = list(PAIR_TYPES)
    else:
        pair_types = []
    rng = random.Random(stable_seed(args.seed, split, var, mode))
    accepted = []
    for i, pair_type in enumerate(pair_types):
        count = n // len(pair_types) + int(i < n % len(pair_types))
        if count == 0:
            continue
        candidates = []
        for pair in all_pairs:
            if pair['pair_type'] != pair_type:
                continue
            sensitive = pair['targets'][var]['Y'] != pair['base_values']['Y']
            if mode in ('controlled', 'sensitive') and not sensitive:
                continue
            candidates.append(pair)
        rng.shuffle(candidates)
        kept = []
        for ix in batches(len(candidates), args.batch_size):
            chunk = [candidates[j] for j in ix]
            if args.clean_filter:
                chunk = predict_correct(engine, chunk, args.batch_size)
            kept.extend(chunk)
            if len(kept) >= count:
                break
        if len(kept) < count:
            raise RuntimeError(f'{split}/{pair_type}: only {len(kept)} clean pairs; generate more rows')
        accepted.extend(kept[:count])
    if mode == 'sensitive':
        candidates = [p for p in all_pairs if p['targets'][var]['Y'] != p['base_values']['Y']]
        rng.shuffle(candidates)
        for ix in batches(len(candidates), args.batch_size):
            chunk = [candidates[j] for j in ix]
            if args.clean_filter:
                chunk = predict_correct(engine, chunk, args.batch_size)
            accepted.extend(chunk)
            if len(accepted) >= n:
                break
        if len(accepted) < n:
            raise RuntimeError(f'{split}/{var}: insufficient sensitive pairs')
        accepted = accepted[:n]
    rng.shuffle(accepted)
    save_json(path, {'settings': stamp, 'pairs': accepted})
    print(f'[DATA] {split} {var} {mode}: {len(accepted)}', flush=True)
    return Bank(engine, accepted)


@torch.no_grad()
def shared_readout_bank(engine, args, split):
    n = args.readout_train_size if split == 'train' else args.readout_val_size
    stamp = dict(model=args.model, dtype=args.dtype, output_space=args.output_space,
                 seed=args.seed, split=split, size=n, clean_filter=args.clean_filter,
                 dataset=dataset_stamp(args, split))
    digest = hashlib.sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest()[:16]
    path = Path(args.root) / 'banks' / f'readout_{split}_{digest}.json'
    if path.exists():
        scenes = [unpack(x) for x in json.loads(path.read_text())['scenes']]
    else:
        from dataclasses import asdict
        rows = load_generated_dataset(args.data_path, split)
        rng = random.Random(stable_seed(args.seed, split, 'readout'))
        indices = list(range(len(rows)))
        rng.shuffle(indices)
        scenes = []
        seen = set()
        for ix in batches(len(indices), args.batch_size):
            chunk = []
            for i in ix:
                item = unpack(rows[indices[i]]['base'])
                if item not in seen:
                    seen.add(item)
                    chunk.append(item)
            if not chunk:
                continue
            if args.clean_filter:
                logits, _ = engine.forward([encode(engine.tok, x) for x in chunk])
                target = torch.tensor([scm(x)['Y'] for x in chunk], device=engine.device)
                chunk = [x for x, ok in zip(chunk, engine.correct(logits, target).cpu().tolist()) if ok]
            scenes.extend(chunk)
            if len(scenes) >= n:
                break
        if len(scenes) < n:
            raise RuntimeError(f'{split}: not enough factual prompts for readout')
        scenes = scenes[:n]
        save_json(path, {'settings': stamp, 'scenes': [asdict(x) for x in scenes]})
    examples = [encode(engine.tok, x) for x in scenes]
    values = {}
    for var in VARS:
        values[var] = torch.tensor([scm(x)[var] for x in scenes])
    return examples, values
