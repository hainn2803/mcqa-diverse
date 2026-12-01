#!/usr/bin/env python3
"""Generate and save immutable FP-controlled train/cal/test banks (two facts by default)."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter

import torch
from diverse_objects_fp_full_vector import (
    OBJECTS, LETTERS, generate_pairs, validate_pair, batches,
    encode_batch, answer_ids, predict, save_jsonl,
)

def group_key(p):
    b = p['base']
    # Old two-object discovery banks remain valid exclusions.
    colors = b.get('colors')
    if colors is None:
        colors = {'ball': b['C1'], 'car': b['C2']}
    return (tuple(sorted(colors.items())), tuple(sorted(b['options'])))


def split_of(key, seed):
    payload = json.dumps([seed, key], separators=(',', ':')).encode()
    v = int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big') / 2**64
    if v < .60:
        return 'train'
    if v < .80:
        return 'cal'
    return 'test'


def make_banks(model, tokenizer, device, ids, args):
    sizes = dict(train=args.n_train, cal=args.n_cal, test=args.n_test)
    banks = {s: [] for s in sizes}
    stats = {s: dict(seen=0, clean_base=0, clean_source=0, clean_both=0) for s in sizes}
    excluded = set()
    if args.exclude_pairs:
        with Path(args.exclude_pairs).open() as f:
            for line in f:
                excluded.add(group_key(json.loads(line)))
    # Different seed from full-vector discovery, group-disjoint by construction.
    for batch in batches(generate_pairs(args.seed + 10000, args.n_objects, args.object_pool, args.max_candidates), args.batch_size):
        candidates, splits = [], []
        for p in batch:
            key = group_key(p)
            if key in excluded:
                continue
            split = split_of(key, args.split_seed)
            if len(banks[split]) >= sizes[split]:
                continue
            validate_pair(p)
            candidates.append(p)
            splits.append(split)
        if not candidates:
            continue
        b, _, bl = encode_batch(tokenizer, [p['base'] for p in candidates], (), device)
        s, _, sl = encode_batch(tokenizer, [p['source'] for p in candidates], (), device)
        bp, br, _ = predict(model, b, bl, ids)
        sp, sr, _ = predict(model, s, sl, ids)
        for i, (p, split) in enumerate(zip(candidates, splits)):
            if len(banks[split]) >= sizes[split]:
                continue
            assert answer_ids(tokenizer, p['base']['prompt']) == ids
            assert answer_ids(tokenizer, p['source']['prompt']) == ids
            y = p['base']['Y']
            okb, oks = bp[i] == y, sp[i] == y
            if args.strict_clean:
                okb = okb and br[i] == ids[LETTERS.index(y)]
                oks = oks and sr[i] == ids[LETTERS.index(y)]
            stat = stats[split]
            stat['seen'] += 1
            stat['clean_base'] += okb
            stat['clean_source'] += oks
            stat['clean_both'] += okb and oks
            if okb and oks:
                p.update(base_pred=bp[i], source_pred=sp[i], base_raw_id=br[i], source_raw_id=sr[i])
                banks[split].append(p)
        if all(len(banks[s]) == sizes[s] for s in sizes):
            break
    for split in sizes:
        if len(banks[split]) != sizes[split]:
            raise RuntimeError(f'Insufficient clean pairs in {split}: {len(banks[split])}/{sizes[split]}')
    keys = {s: {group_key(p) for p in bank} for s, bank in banks.items()}
    assert not (keys['train'] & keys['cal'] or keys['train'] & keys['test'] or keys['cal'] & keys['test'])
    for k in keys.values():
        assert not (k & excluded)
    print('Clean split stats:', stats, flush=True)
    return banks, stats, len(excluded)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_output(path):
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Refusing to overwrite nonempty output: {path}")


def load_dataset(folder, model, dtype):
    folder = Path(folder)
    meta = json.loads((folder / 'metadata.json').read_text())
    if meta['schema'] != 'fp_controlled_v1':
        raise ValueError('Unsupported dataset schema')
    if meta['model'] != model or meta['dtype'] != dtype:
        raise ValueError('Dataset clean filtering model/dtype differs from requested model/dtype')
    banks = {}
    seen_ids = set()
    seen_keys = set()
    for split in ('train', 'cal', 'test'):
        path = folder / f'{split}_pairs.jsonl'
        if file_hash(path) != meta['sha256'][split]:
            raise ValueError(f'Dataset hash mismatch: {path}')
        bank = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(bank) != meta['sizes'][split] or not bank:
            raise ValueError(f'Invalid split size: {split}')
        keys = set()
        for pair in bank:
            validate_pair(pair)
            if len(pair['base']['order']) != meta['n_objects']:
                raise ValueError('Unexpected number of objects per prompt')
            if not set(pair['base']['order']) <= set(meta['object_pool']):
                raise ValueError('Unexpected object identity')
            if pair['pair_id'] in seen_ids:
                raise ValueError('Duplicate pair ID')
            seen_ids.add(pair['pair_id'])
            keys.add(group_key(pair))
        if keys & seen_keys:
            raise ValueError('Group leakage between splits')
        seen_keys.update(keys)
        banks[split] = bank
    return banks, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='meta-llama/Llama-3.1-8B')
    parser.add_argument('--dtype', choices=['bfloat16','float16','float32'], default='bfloat16')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--n-objects', type=int, choices=[2,3,4], default=2)
    parser.add_argument('--object-pool', nargs='+', default=list(OBJECTS))
    parser.add_argument('--n-train', type=int, default=800)
    parser.add_argument('--n-cal', type=int, default=400)
    parser.add_argument('--n-test', type=int, default=400)
    parser.add_argument('--max-candidates', type=int, default=100000)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--split-seed', type=int, default=0)
    parser.add_argument('--strict-clean', action='store_true')
    parser.add_argument('--exclude-pairs', help='Exclude all groups in existing discovery pairs.jsonl')
    parser.add_argument('--output', default='data_fp_diverse_seed0')
    args = parser.parse_args()
    output = Path(args.output)
    check_output(output)
    if min(args.n_train, args.n_cal, args.n_test, args.batch_size) <= 0:
        parser.error('Counts must be positive')
    if args.exclude_pairs and not Path(args.exclude_pairs).is_file():
        parser.error(f'Exclusion file missing: {args.exclude_pairs}')
    example = next(generate_pairs(args.seed, args.n_objects, args.object_pool, args.max_candidates))
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    tokenizer.padding_side = 'right'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    ids = answer_ids(tokenizer, example['base']['prompt'])
    banks, stats, n_excluded = make_banks(model, tokenizer, device, ids, args)
    check_output(output)
    output.mkdir(parents=True, exist_ok=True)
    hashes, distributions = {}, {}
    for split, bank in banks.items():
        path = output / f'{split}_pairs.jsonl'
        save_jsonl(path, bank)
        hashes[split] = file_hash(path)
        distributions[split] = {
            'query': dict(Counter(p['base']['X'] for p in bank)),
            'transition': dict(Counter(f"{p['base']['FP']}->{p['source']['FP']}" for p in bank)),
        }
    meta = dict(vars(args), schema='fp_controlled_v1', sizes={s: len(b) for s,b in banks.items()},
                sha256=hashes, clean=stats, excluded_groups=n_excluded,
                answer_ids=dict(zip(LETTERS, ids)), distributions=distributions,
                split_group='sorted object-color mapping, sorted options')
    (output / 'metadata.json').write_text(json.dumps(meta, indent=2))
    load_dataset(output, args.model, args.dtype)
    print(json.dumps(distributions, indent=2))
    print('Dataset:', output)


if __name__ == '__main__':
    main()
