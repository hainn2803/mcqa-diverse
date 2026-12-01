#!/usr/bin/env python3
"""Frozen Q/FP handle diagnostic: sentence index vs color occurrence index.
Default: 3 colored objects + one non-color sentence, four answer choices.
Generate matched reference / agree / disagree triples; eval uses the existing
FP helper and the exact frozen SDAS subspace, without optimization.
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

GROUPS = ('reference', 'agree', 'disagree')
FILLER = 'The room is quiet.'


def example(colors, order, query, options, quiet_slot=None):
    ex = make_example(colors, order, query, options)
    statements = [f'The {obj} is {colors[obj]}.' for obj in order]
    statement_colors = [colors[obj] for obj in order]
    if quiet_slot is not None:
        statements.insert(quiet_slot, FILLER)
        statement_colors.insert(quiet_slot, None)
    context = '\n'.join(statements)
    prefix = context + '\n\nWhich color is the '
    question = prefix + query + '?'
    prompt = question + '\n\n'
    for letter, color in zip(LETTERS, options):
        prompt += f'{letter}. {color}\n'
    prompt += '\nAnswer:'
    ci = order.index(query)
    si = ci + int(quiet_slot is not None and quiet_slot <= ci)
    ex.update(prompt=prompt, spans={
        'question_object': (len(prefix), len(prefix) + len(query)),
        'question_mark': (len(question)-1, len(question)),
    }, statement_index=si, color_index=ci, quiet_slot=quiet_slot,
        statements=statements, statement_colors=statement_colors,
        color_mentions=[colors[obj] for obj in order])
    assert statement_colors[si] == ex['C_chosen']
    assert prompt[slice(*ex['spans']['question_object'])] == query
    return ex


def layouts(n):
    """Choose matched layouts with distinct, valid targets in disagree.
    Keep both ordinal hypotheses within the 0..3 trained index range.
    No hypothetical retrieval ever targets the filler itself.
    """
    valid = []
    for i, j in itertools.permutations(range(n), 2):
        for bslot in range(n+1):
            if i + int(bslot <= i) >= 4:
                continue
            base_slots = list(range(n))
            base_slots.insert(bslot, None)
            for a_slot, d_slot in itertools.permutations(range(n+1), 2):
                a_idx = j + int(a_slot <= j)
                d_idx = j + int(d_slot <= j)
                if a_idx >= 4 or d_idx >= 4:
                    continue
                if base_slots[a_idx] != j:
                    continue
                if base_slots[d_idx] in (None, i, j):
                    continue
                valid.append((i, j, bslot, a_slot, d_slot))
    if not valid:
        raise ValueError('No valid layouts')
    return valid


def make_row(group, count, base, source):
    assert base['X'] == source['X']
    assert base['colors'] == source['colors']
    assert base['options'] == source['options']
    assert base['Y'] == source['Y']
    assert sorted(base['statements']) == sorted(source['statements'])
    s_idx = source['statement_index']
    c_idx = source['color_index']
    statement_color = base['statement_colors'][s_idx]
    occurrence_color = base['color_mentions'][c_idx]
    assert statement_color is not None
    y_statement = LETTERS[base['options'].index(statement_color)]
    y_color_index = LETTERS[base['options'].index(occurrence_color)]
    y_base = base['Y']
    assert y_statement != y_base and y_color_index != y_base
    if group == 'disagree':
        assert len({y_statement, y_color_index, y_base}) == 3
        assert source['statement_index'] != source['color_index'] or base['quiet_slot'] is not None
    else:
        assert y_statement == y_color_index
    return dict(pair_id=f'{group}_{count}', matched_id=count, group=group,
                base=base, source=source, y_statement=y_statement,
                y_color_index=y_color_index, y_base=y_base)


def generate(n_pairs, seed, n_objects=3, object_pool=OBJECTS):
    rng = random.Random(seed)
    pool = tuple(object_pool)
    if n_objects not in (3, 4) or len(set(pool)) != len(pool) or len(pool) < n_objects or n_pairs < 1:
        raise ValueError('Need 3 or 4 objects, unique pool and positive pair count')
    strata = list(itertools.product(pool, layouts(n_objects)))
    seen = set()
    count = 0
    attempts = 0
    while count < n_pairs:
        rng.shuffle(strata)
        for query, (i, j, bslot, a_slot, d_slot) in strata:
            attempts += 1
            if attempts > n_pairs * 100:
                raise RuntimeError('Too many duplicate attempts')
            order = rng.sample([o for o in pool if o != query], n_objects-1)
            order.insert(i, query)
            options = rng.sample(COLORS, 4)
            colors = dict(zip(order, rng.sample(options, n_objects)))
            moved = order.copy()
            moved[i], moved[j] = moved[j], moved[i]
            base = example(colors, order, query, options, bslot)
            ref_base = example(colors, order, query, options)
            ref_source = example(colors, moved, query, options)
            agree_source = example(colors, moved, query, options, a_slot)
            disagree_source = example(colors, moved, query, options, d_slot)
            key = (base['prompt'], agree_source['prompt'], disagree_source['prompt'])
            if key in seen:
                continue
            seen.add(key)
            yield make_row('reference', count, ref_base, ref_source)
            yield make_row('agree', count, base, agree_source)
            yield make_row('disagree', count, base, disagree_source)
            count += 1
            if count == n_pairs:
                return


def check_output(out):
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f'{out} already contains files')


def create_dataset(args):
    out = Path(args.output)
    check_output(out)
    rows = list(generate(args.n_pairs, args.seed, args.n_objects, args.object_pool))
    out.mkdir(parents=True, exist_ok=True)
    save_jsonl(out / 'pairs.jsonl', rows)
    metadata = dict(n_pairs_per_group=args.n_pairs, seed=args.seed,
                    n_objects=args.n_objects, object_pool=args.object_pool,
                    filler=FILLER, groups=GROUPS, index_base=0,
                    clean_filter='deferred to evaluation',
                    layout_counts=dict(Counter(str((p['base']['color_index'], p['source']['color_index']))
                                              for p in rows if p['group']=='disagree')))
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    print(f'Saved {len(rows)} pairs to {out}')
    for p in rows[:3]:
        print(p['group'], 'statement:', p['y_statement'], 'color-index:', p['y_color_index'], 'base:', p['y_base'])


def subspace_hook(donor, indices, basis):
    def hook(module, inputs, output):
        h = hidden(output)
        rows = torch.arange(h.shape[0], device=h.device)
        idx = indices.to(h.device)
        x = h[rows, idx].float()
        q = basis.to(h.device)
        patched = x + ((donor.to(h.device).float() - x) @ q) @ q.T
        updated = h.clone()
        updated[rows, idx] = patched.to(h.dtype)
        return replace_hidden(output, updated)
    return hook


def summarize(rows, matched_ids=None):
    clean = [r for r in rows if r['clean_both'] and
             (matched_ids is None or r['matched_id'] in matched_ids)]
    n = len(clean)
    result = dict(total=len(rows), n_clean=n, coverage=n/len(rows) if rows else None)
    for key in ('statement', 'color_index', 'base'):
        hits = sum(r['Y_pred'] == r['Y_'+key] for r in clean)
        result[key+'_n'] = hits
        result[key+'_acc'] = hits/n if n else None
    other = sum(r['Y_pred'] not in (r['Y_statement'], r['Y_color_index'], r['Y_base']) for r in clean)
    result['other_n'] = other
    result['other_acc'] = other/n if n else None
    return result


@torch.inference_mode()
def evaluate(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out = Path(args.output)
    check_output(out)
    bank = [json.loads(line) for line in (Path(args.dataset)/'pairs.jsonl').read_text().splitlines()]
    if not bank:
        raise ValueError('Empty dataset')
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    layer, position = ckpt['layer'], ckpt['position']
    if position not in ('question_object', 'question_mark'):
        raise ValueError('Expected a pre-options Q checkpoint')
    basis = ckpt['basis'].float().to(args.device)
    eye = torch.eye(basis.shape[1], device=basis.device)
    if not torch.allclose(basis.T @ basis, eye, atol=1e-4, rtol=1e-4):
        raise ValueError('Non-orthonormal checkpoint basis')
    tokenizer = AutoTokenizer.from_pretrained(ckpt['model'], use_fast=True)
    tokenizer.padding_side = 'right'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(ckpt['model'], torch_dtype=getattr(torch,args.dtype)).to(args.device).eval()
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
        handle = block.register_forward_hook(cache_hook(cache, layer, sp))
        try:
            clean_s, _, _ = predict(model, s, sl, ids)
        finally:
            handle.remove()
        handle = block.register_forward_hook(subspace_hook(cache[layer, position], bp[position], basis))
        try:
            pred, raw, logits = predict(model, b, bl, ids)
        finally:
            handle.remove()
        for k, p in enumerate(batch):
            base, source = p['base'], p['source']
            rows.append(dict(pair_id=p['pair_id'], matched_id=p['matched_id'], group=p['group'],
                query=base['X'], statement_index_base=base['statement_index'],
                statement_index_source=source['statement_index'], color_index_base=base['color_index'],
                color_index_source=source['color_index'], quiet_slot_base=base['quiet_slot'],
                quiet_slot_source=source['quiet_slot'], Y_base=p['y_base'], Y_source=source['Y'],
                Y_statement=p['y_statement'], Y_color_index=p['y_color_index'],
                clean_base=clean_b[k], clean_source=clean_s[k],
                clean_both=int(clean_b[k]==base['Y'] and clean_s[k]==source['Y']),
                Y_pred=pred[k], raw_token_id=raw[k],
                **{f'logit_{letter}':score for letter,score in zip(LETTERS,logits[k])}))
    clean_counts = Counter(r['matched_id'] for r in rows if r['clean_both'])
    matched_ids = {i for i,n in clean_counts.items() if n == len(GROUPS)}
    by_group = {g:[r for r in rows if r['group']==g] for g in GROUPS}
    summary = dict(layer=layer, position=position, checkpoint=args.checkpoint,
        groups={g:summarize(by_group[g]) for g in GROUPS},
        matched_clean_groups={g:summarize(by_group[g], matched_ids) for g in GROUPS},
        note='Only disagree has distinct statement/color-index/base predictions. Reference and agree overlap. Restricted A/B/C/D scores. Clean matching is across all three groups.')
    out.mkdir(parents=True, exist_ok=True)
    with (out/'predictions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out/'metrics.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    g=sub.add_parser('generate')
    g.add_argument('--n-pairs',type=int,default=400)
    g.add_argument('--n-objects',type=int,choices=[3,4],default=3)
    g.add_argument('--seed',type=int,default=2027)
    g.add_argument('--object-pool',nargs='+',default=list(OBJECTS))
    g.add_argument('--output',required=True)
    e=sub.add_parser('eval')
    e.add_argument('--dataset',required=True)
    e.add_argument('--checkpoint',required=True)
    e.add_argument('--batch-size',type=int,default=8)
    e.add_argument('--device',default='cuda:0')
    e.add_argument('--dtype',choices=['bfloat16','float16','float32'],default='bfloat16')
    e.add_argument('--output',required=True)
    args=p.parse_args()
    if args.mode=='generate':
        create_dataset(args)
    else:
        if args.batch_size < 1:
            p.error('batch-size must be positive')
        evaluate(args)


if __name__=='__main__':
    main()
