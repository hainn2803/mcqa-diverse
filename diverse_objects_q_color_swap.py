#!/usr/bin/env python3
"""Generate color-swap diagnostic pairs and evaluate a frozen FP/Q DAS handle.
Requires diverse_objects_fp_full_vector.py from the existing FP experiment.
All Q indices below are zero-based; helper FP/AP fields are one-based.
"""
import argparse
import csv
import itertools
import json
import random
from collections import Counter
from pathlib import Path

import torch
from diverse_objects_fp_full_vector import (
    OBJECTS, COLORS, LETTERS, make_example, batches, encode_batch,
    answer_ids, predict, cache_hook, hidden, replace_hidden, save_jsonl,
)

GROUPS = ('reference', 'color_swap', 'position_color_swap')


def generate(n, seed, pool=OBJECTS):
    rng = random.Random(seed)
    pool = tuple(pool)
    if len(set(pool)) != len(pool) or len(pool) < 4 or n < 1:
        raise ValueError('Need >=4 unique objects and positive pairs per group')
    strata = list(itertools.product(pool, itertools.permutations(range(4), 3)))
    seen = set()
    count = 0
    while count < n:
        rng.shuffle(strata)
        for query, (i, j, k) in strata:
            order = rng.sample([x for x in pool if x != query], 3)
            order.insert(i, query)
            options = rng.sample(COLORS, 4)
            colors = dict(zip(order, rng.sample(options, 4)))
            base = make_example(colors, order, query, options)
            moved = order.copy()
            moved[i], moved[j] = moved[j], moved[i]
            swapped = colors.copy()
            other = order[k]  # distinct from query and the target statement's object
            swapped[query], swapped[other] = swapped[other], swapped[query]
            swapped_options = options.copy()
            a, b = options.index(colors[query]), options.index(swapped[query])
            swapped_options[a], swapped_options[b] = swapped_options[b], swapped_options[a]
            sources = {
                'reference': make_example(colors, moved, query, options),
                'color_swap': make_example(swapped, order, query, swapped_options),
                'position_color_swap': make_example(swapped, moved, query, swapped_options),
            }
            key = tuple([base['prompt']] + [sources[g]['prompt'] for g in GROUPS])
            if key in seen:
                continue
            seen.add(key)
            for group in GROUPS:
                source = sources[group]
                q_b, q_s = base['FP'] - 1, source['FP'] - 1
                y_position = LETTERS[options.index(colors[order[q_s]])]
                y_color = LETTERS[options.index(source['C_chosen'])]
                y_base = base['Y']
                assert base['X'] == source['X'] and base['Y'] == source['Y']
                assert base['AP'] == source['AP'] and base['AT'] == source['AT']
                assert set(base['options']) == set(source['options'])
                if group == 'reference':
                    assert q_b != q_s and y_position != y_base and y_color == y_base
                elif group == 'color_swap':
                    assert q_b == q_s and y_position == y_base and y_color != y_base
                else:
                    assert q_b != q_s and len({y_position, y_color, y_base}) == 3
                yield dict(pair_id=f'{group}_{count}', matched_id=count, group=group,
                           base=base, source=source, Q_base=q_b, Q_source=q_s,
                           y_position=y_position, y_color=y_color, y_base=y_base,
                           y_object=y_base, y_source_answer=source['Y'])
            count += 1
            if count == n:
                return


def create_dataset(args):
    out = Path(args.output)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(out)
    rows = list(generate(args.n_pairs, args.seed, args.object_pool))
    out.mkdir(parents=True, exist_ok=True)
    save_jsonl(out / 'pairs.jsonl', rows)
    (out / 'metadata.json').write_text(json.dumps(dict(n_pairs_per_group=args.n_pairs,
        seed=args.seed, object_pool=args.object_pool, n_objects=4, groups=list(GROUPS),
        clean_filter='deferred to evaluator', n_total=len(rows)), indent=2))
    print(f'Saved {len(rows)} pairs to {out}; {args.n_pairs} per group')


def subspace_hook(donor, indices, basis):
    def hook(module, inputs, output):
        h = hidden(output)
        rows = torch.arange(h.shape[0], device=h.device)
        idx = indices.to(h.device)
        x = h[rows, idx].float()
        q = basis.to(h.device)
        patched = x + ((donor.to(h.device).float() - x) @ q) @ q.T
        result = h.clone()
        result[rows, idx] = patched.to(h.dtype)
        return replace_hidden(output, result)
    return hook


@torch.inference_mode()
def evaluate(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out = Path(args.output)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(out)
    with (Path(args.dataset) / 'pairs.jsonl').open() as f:
        bank = [json.loads(line) for line in f]
    if not bank:
        raise ValueError('Empty dataset')
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    layer, position = ckpt['layer'], ckpt['position']
    if position not in ('question_object', 'question_mark'):
        raise ValueError('Expected a pre-options Q checkpoint')
    basis = ckpt['basis'].float().to(args.device)
    eye = torch.eye(basis.shape[1], device=basis.device)
    if not torch.allclose(basis.T @ basis, eye, atol=1e-4, rtol=1e-4):
        raise ValueError('Checkpoint basis is not orthonormal')
    tokenizer = AutoTokenizer.from_pretrained(ckpt['model'], use_fast=True)
    tokenizer.padding_side = 'right'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(ckpt['model'], torch_dtype=getattr(torch, args.dtype)).to(args.device).eval()
    model.requires_grad_(False)
    block = model.model.layers[layer]
    assert basis.shape[0] == model.config.hidden_size
    ids = answer_ids(tokenizer, bank[0]['base']['prompt'])
    rows = []
    for batch in batches(bank, args.batch_size):
        b, bp, bl = encode_batch(tokenizer, [p['base'] for p in batch], [position], args.device)
        s, sp, sl = encode_batch(tokenizer, [p['source'] for p in batch], [position], args.device)
        clean_b, _, _ = predict(model, b, bl, ids)
        cache = {}
        hook = block.register_forward_hook(cache_hook(cache, layer, sp))
        try:
            clean_s, _, _ = predict(model, s, sl, ids)
        finally:
            hook.remove()
        donor = cache[layer, position]
        hook = block.register_forward_hook(subspace_hook(donor, bp[position], basis))
        try:
            pred, raw, logits = predict(model, b, bl, ids)
        finally:
            hook.remove()
        for k, p in enumerate(batch):
            rows.append(dict(pair_id=p['pair_id'], matched_id=p['matched_id'], group=p['group'],
                query=p['base']['X'], Q_base=p['Q_base'], Q_source=p['Q_source'],
                base_color=p['base']['C_chosen'], source_color=p['source']['C_chosen'],
                Y_base=p['y_base'], Y_source=p['source']['Y'], Y_position=p['y_position'],
                Y_color=p['y_color'], clean_base=clean_b[k], clean_source=clean_s[k],
                clean_both=int(clean_b[k] == p['base']['Y'] and clean_s[k] == p['source']['Y']),
                Y_pred=pred[k], raw_token_id=raw[k],
                **{f'logit_{letter}': score for letter, score in zip(LETTERS, logits[k])}))
    # Report ordinary clean-pair scores and matched-clean scores (all 3 variants correct).
    counts = Counter(r['matched_id'] for r in rows if r['clean_both'])
    matched_clean = {k for k, v in counts.items() if v == len(GROUPS)}
    def summarize(group, matched_only=False):
        all_rows = [r for r in rows if r['group'] == group]
        clean = [r for r in all_rows if r['clean_both'] and (not matched_only or r['matched_id'] in matched_clean)]
        n = len(clean)
        stat = dict(total=len(all_rows), n_clean=n, coverage=n/len(all_rows) if all_rows else None)
        for key in ('position', 'color', 'base'):
            target = 'Y_' + key
            hits = sum(r['Y_pred'] == r[target] for r in clean)
            stat[key+'_n'] = hits
            stat[key+'_acc'] = hits/n if n else None
        other = sum(r['Y_pred'] not in (r['Y_position'], r['Y_color'], r['Y_base']) for r in clean)
        stat['other_n'] = other
        stat['other_acc'] = other/n if n else None
        return stat
    summary = dict(layer=layer, position=position, checkpoint=args.checkpoint,
        groups={g: summarize(g) for g in GROUPS}, matched_clean_groups={g: summarize(g, True) for g in GROUPS},
        note='Hypothesis scores can overlap in reference and color_swap; only position_color_swap has three distinct targets. Scores restricted to A/B/C/D.')
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'predictions.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / 'metrics.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    g = sub.add_parser('generate')
    g.add_argument('--n-pairs', type=int, default=400, help='Matched examples per group')
    g.add_argument('--seed', type=int, default=2026)
    g.add_argument('--object-pool', nargs='+', default=list(OBJECTS))
    g.add_argument('--output', required=True)
    e = sub.add_parser('eval')
    e.add_argument('--dataset', required=True)
    e.add_argument('--checkpoint', required=True)
    e.add_argument('--batch-size', type=int, default=8)
    e.add_argument('--dtype', choices=['bfloat16','float16','float32'], default='bfloat16')
    e.add_argument('--device', default='cuda:0')
    e.add_argument('--output', required=True)
    args = p.parse_args()
    if args.mode == 'generate':
        create_dataset(args)
    else:
        if args.batch_size < 1:
            p.error('batch size must be positive')
        evaluate(args)


if __name__ == '__main__':
    main()
