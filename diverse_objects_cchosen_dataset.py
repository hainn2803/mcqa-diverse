#!/usr/bin/env python3
"""C_chosen-controlled dataset, 2–4 facts sampled from a diverse object pool.
Requires diverse_objects_fp_full_vector.py alongside (shared model/tokenizer helpers).
"""
import argparse
import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path

import torch
from diverse_objects_fp_full_vector import (
    OBJECTS, COLORS, LETTERS, make_example as fp_example,
    batches, encode_batch, answer_ids, predict, save_jsonl,
)

SCHEMA = 'cchosen_controlled_v2'
LEGACY_SCHEMA = 'cchosen_controlled_v1'
POSITIONS = ('context_end', 'question_which', 'question_color', 'question_is',
             'question_the', 'question_object', 'question_mark', 'last_token')


def make_example(colors, order, query, options):
    ex = fp_example(colors, order, query, options)
    start = ex['spans']['question_color'][0] - len('Which ')
    for name, word, offset in [('question_which', 'Which', 0),
                               ('question_the', 'the', len('Which color is '))]:
        lo = start + offset
        hi = lo + len(word)
        assert ex['prompt'][lo:hi] == word
        ex['spans'][name] = (lo, hi)
    return ex


def make_pair(colors, order, query, options, new_color):
    base = make_example(colors, order, query, options)
    old_color = colors[query]
    assert new_color in options and new_color != old_color
    source_colors = dict(colors)
    swap_object = next((obj for obj in order if colors[obj] == new_color), None)
    if swap_object is not None:
        source_colors[swap_object] = old_color
    source_colors[query] = new_color
    source_options = list(options)
    i, j = options.index(old_color), options.index(new_color)
    source_options[i], source_options[j] = source_options[j], source_options[i]
    source = make_example(source_colors, order, query, source_options)
    pair = dict(base=base, source=source, cf_color=new_color, cf_ap=j+1,
                y_cf=LETTERS[j], variable='C_chosen', swap_object=swap_object)
    validate_pair(pair)
    return pair


def validate_pair(p):
    b, s = p['base'], p['source']
    for key in ('order', 'X', 'FP', 'AP', 'AT', 'Y'):
        assert b[key] == s[key], key
    n = len(b['order'])
    assert 2 <= n <= 4 and len(set(b['order'])) == n
    assert set(b['colors']) == set(s['colors']) == set(b['order'])
    q = b['X']
    assert b['colors'][q] != s['colors'][q]
    swap_object = next((o for o in b['order'] if b['colors'][o] == s['colors'][q]), None)
    assert p.get('swap_object') == swap_object
    expected_colors = dict(b['colors'])
    expected_colors[q] = s['colors'][q]
    if swap_object is not None:
        expected_colors[swap_object] = b['colors'][q]
    assert s['colors'] == expected_colors
    assert set(b['options']) == set(s['options']) and len(set(b['options'])) == 4
    for ex in (b, s):
        expected = make_example(ex['colors'], ex['order'], q, ex['options'])
        for key in ('prompt', 'FP', 'C_chosen', 'AP', 'AT', 'Y'):
            assert ex[key] == expected[key], key
        assert set(ex['colors'].values()) <= set(ex['options'])
        assert len(set(ex['colors'].values())) == n
        assert {k: list(v) for k,v in ex['spans'].items()} == {k: list(v) for k,v in expected['spans'].items()}
    expected_options = b['options'].copy()
    i = b['AP'] - 1
    j = b['options'].index(s['C_chosen'])
    expected_options[i], expected_options[j] = expected_options[j], expected_options[i]
    assert s['options'] == expected_options
    assert p['cf_color'] == s['C_chosen'] and p['cf_ap'] == j+1
    assert p['y_cf'] == LETTERS[j] != b['Y'] == s['Y']


def generate_pairs(seed, object_pool=OBJECTS, limit=100000, n_objects=2, color_mode='auto'):
    rng = random.Random(seed)
    pool = tuple(object_pool)
    if not 2 <= n_objects <= min(4, len(pool)) or len(set(pool)) != len(pool):
        raise ValueError('Need 2–4 distinct objects per prompt')
    if color_mode not in ('auto', 'swap', 'unused') or (n_objects == 4 and color_mode == 'unused'):
        raise ValueError('Four objects require color swaps with four distinct answer choices')
    strata = list(itertools.product(pool, range(n_objects)))
    seen = set()
    for _ in range(limit * 20):
        rng.shuffle(strata)
        for query, fp in strata:
            order = rng.sample([x for x in pool if x != query], n_objects - 1)
            order.insert(fp, query)
            options = rng.sample(COLORS, 4)
            colors = dict(zip(order, rng.sample(options, n_objects)))
            if color_mode == 'swap' or n_objects == 4:
                candidates = [colors[o] for o in order if o != query]
            else:
                candidates = [c for c in options if c not in colors.values()]
            new_color = rng.choice(candidates)
            p = make_pair(colors, order, query, options, new_color)
            key = tuple(sorted([p['base']['prompt'], p['source']['prompt']]))
            if key in seen:
                continue
            p['pair_id'] = len(seen)
            seen.add(key)
            yield p
            if len(seen) >= limit:
                return


def group_key(p):
    b = p['base']
    # Group even across color assignments, queries, and option/fact permutations.
    return (tuple(sorted(b['order'])), tuple(sorted(b['options'])))


def split_of(key, seed):
    h = hashlib.sha256(json.dumps([seed,key]).encode()).digest()
    v = int.from_bytes(h[:8], 'big') / 2**64
    return 'train' if v < .6 else 'cal' if v < .8 else 'test'


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_output(path):
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f'Refusing to overwrite nonempty output: {path}')


def make_banks(model, tokenizer, device, ids, args):
    sizes = dict(train=args.n_train, cal=args.n_cal, test=args.n_test)
    banks = {s: [] for s in sizes}
    stats = {s: dict(seen=0, clean_base=0, clean_source=0, clean_both=0) for s in sizes}
    for batch in batches(generate_pairs(args.seed, args.object_pool, args.max_candidates, args.n_objects, args.color_mode), args.batch_size):
        pairs, splits = [], []
        for p in batch:
            split = split_of(group_key(p), args.split_seed)
            if len(banks[split]) < sizes[split]:
                pairs.append(p)
                splits.append(split)
        if not pairs:
            continue
        b, _, bl = encode_batch(tokenizer, [p['base'] for p in pairs], (), device)
        s, _, sl = encode_batch(tokenizer, [p['source'] for p in pairs], (), device)
        bp, br, _ = predict(model, b, bl, ids)
        sp, sr, _ = predict(model, s, sl, ids)
        for i, (p, split) in enumerate(zip(pairs, splits)):
            if len(banks[split]) >= sizes[split]:
                continue
            assert answer_ids(tokenizer, p['base']['prompt']) == ids
            assert answer_ids(tokenizer, p['source']['prompt']) == ids
            y = p['base']['Y']
            okb, oks = bp[i] == y, sp[i] == y
            if args.strict_clean:
                okb = okb and br[i] == ids[LETTERS.index(y)]
                oks = oks and sr[i] == ids[LETTERS.index(y)]
            st = stats[split]
            st['seen'] += 1
            st['clean_base'] += okb
            st['clean_source'] += oks
            st['clean_both'] += okb and oks
            if okb and oks:
                p.update(base_pred=bp[i], source_pred=sp[i], base_raw_id=br[i], source_raw_id=sr[i])
                banks[split].append(p)
        if all(len(banks[s]) == sizes[s] for s in sizes):
            break
    for s, n in sizes.items():
        if len(banks[s]) != n:
            raise RuntimeError(f'Insufficient clean pairs: {s} {len(banks[s])}/{n}')
    return banks, stats


def load_dataset(folder, model, dtype):
    folder = Path(folder)
    meta = json.loads((folder / 'metadata.json').read_text())
    if meta['schema'] not in (SCHEMA, LEGACY_SCHEMA) or meta['model'] != model or meta['dtype'] != dtype:
        raise ValueError('Dataset schema or clean-filter model/dtype mismatch')
    banks, keys, ids = {}, set(), set()
    for split in ('train','cal','test'):
        path = folder / f'{split}_pairs.jsonl'
        if file_hash(path) != meta['sha256'][split]:
            raise ValueError(f'Dataset hash mismatch: {path}')
        bank = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        if not bank or len(bank) != meta['sizes'][split]:
            raise ValueError(f'Invalid split size: {split}')
        split_keys = set()
        for p in bank:
            validate_pair(p)
            if len(p['base']['order']) != meta.get('n_objects', 2):
                raise ValueError('Unexpected object count')
            if p['pair_id'] in ids or not set(p['base']['order']) <= set(meta['object_pool']):
                raise ValueError('Duplicate pair or unexpected objects')
            ids.add(p['pair_id'])
            split_keys.add(group_key(p))
        if split_keys & keys:
            raise ValueError('Group leakage')
        keys.update(split_keys)
        banks[split] = bank
    return banks, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='meta-llama/Llama-3.1-8B')
    p.add_argument('--dtype', choices=['bfloat16','float16','float32'], default='bfloat16')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--object-pool', nargs='+', default=list(OBJECTS))
    p.add_argument('--n-objects', type=int, choices=[2,3,4], default=2)
    p.add_argument('--color-mode', choices=['auto','swap','unused'], default='auto')
    p.add_argument('--n-train', type=int, default=800)
    p.add_argument('--n-cal', type=int, default=400)
    p.add_argument('--n-test', type=int, default=400)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--split-seed', type=int, default=0)
    p.add_argument('--max-candidates', type=int, default=100000)
    p.add_argument('--strict-clean', action='store_true')
    p.add_argument('--output', default='data_cchosen_diverse_seed0')
    args = p.parse_args()
    if min(args.n_train,args.n_cal,args.n_test,args.batch_size,args.max_candidates) < 1:
        p.error('Counts must be positive')
    output = Path(args.output)
    check_output(output)
    example = next(generate_pairs(args.seed,args.object_pool,1,args.n_objects,args.color_mode))
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    tok.padding_side = 'right'
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = torch.device(args.device)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch,args.dtype)).to(device).eval()
    ids = answer_ids(tok, example['base']['prompt'])
    banks, stats = make_banks(model,tok,device,ids,args)
    check_output(output)
    output.mkdir(parents=True, exist_ok=True)
    hashes, distributions = {}, {}
    for split, bank in banks.items():
        path = output / f'{split}_pairs.jsonl'
        save_jsonl(path,bank)
        hashes[split] = file_hash(path)
        distributions[split] = {'query':dict(Counter(p['base']['X'] for p in bank)),
                                'fp':dict(Counter(p['base']['FP'] for p in bank)),
                                'swap_object':dict(Counter(str(p['swap_object']) for p in bank)),
                                'color_transition':dict(Counter(f"{p['base']['C_chosen']}->{p['source']['C_chosen']}" for p in bank))}
    meta = dict(vars(args), schema=SCHEMA, sizes={s:len(b) for s,b in banks.items()},
                sha256=hashes, clean=stats, answer_ids=dict(zip(LETTERS,ids)), distributions=distributions,
                split_group='unordered object identities and unordered options')
    (output/'metadata.json').write_text(json.dumps(meta,indent=2))
    load_dataset(output,args.model,args.dtype)
    print('Clean split stats:',stats)
    print('Dataset:',output)


if __name__ == '__main__':
    main()
