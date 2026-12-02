#!/usr/bin/env python3
"""Replace some or all of Q's balanced row-swap training pairs with strict-controlled pairs.
All other banks, including Q cal/test, are copied without changes.
"""
import argparse
import itertools
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from mcqa_relative_dataset import (
    COLORS, LETTERS, SCHEMA, answer_ids, bank_path, candidate, final_logits,
    pair_in_split, q_transition, q_transition_quota, read_bank, render, sha,
    token_positions, validate,
)


def pair_key(p):
    return tuple(sorted(render(p[side])[0] for side in ('base', 'source')))


def make_mixed_train(rows, meta, seen, clean_filter, seed, batch_size, max_candidates, strict_count=400):
    layout = meta['layout']
    split_seed = meta['split_seed']
    rng = random.Random(seed)
    assert len(rows) % 2 == 0
    assert all(p.get('q_style', 'row_swap') == 'row_swap' for p in rows)
    n = len(rows)
    assert strict_count in (n // 2, n)
    row_count = n - strict_count
    quota = q_transition_quota(n, split_seed)
    row_quota = q_transition_quota(row_count, split_seed)
    strict_quota = {t: quota[t] - row_quota[t] for t in quota}
    assert sum(strict_quota.values()) == strict_count
    row_counts = Counter()
    mixed = []
    rng.shuffle(rows)
    for p in rows:
        t = q_transition(p, layout)
        if row_counts[t] < row_quota[t]:
            mixed.append(dict(p, q_style='row_swap', original_pair_id=p['pair_id']))
            row_counts[t] += 1
    assert all(row_counts[t] == row_quota[t] for t in row_quota)
    assert len(mixed) == row_count

    groups = list(itertools.combinations(COLORS, 4))
    strict_counts = Counter()
    stats = Counter()
    attempts = 0
    while sum(strict_counts.values()) < strict_count and attempts < max_candidates:
        proposals = []
        for _ in range(min(batch_size, max_candidates - attempts)):
            attempts += 1
            p = candidate(rng, rng.choice(groups), 'Q', 'controlled', layout,
                          q_style='strict_controlled')
            if p is None:
                continue
            t = q_transition(p, layout)
            if strict_counts[t] >= strict_quota[t]:
                continue
            if not pair_in_split(p, 'train', split_seed):
                continue
            validate(p, layout, 'Q', 'controlled')
            key = pair_key(p)
            if key in seen:
                continue
            seen.add(key)
            proposals.append(p)
        if not proposals:
            continue
        for p, result in zip(proposals, clean_filter(proposals, stats), strict=True):
            if result is None:
                continue
            t = q_transition(p, layout)
            if strict_counts[t] >= strict_quota[t]:
                continue
            p['base_pred'], p['source_pred'] = result
            assert p['base_pred'] == p['base_values']['Y']
            assert p['source_pred'] == p['source_values']['Y']
            mixed.append(p)
            strict_counts[t] += 1
    if strict_counts != strict_quota:
        missing = {t: strict_quota[t] - strict_counts[t] for t in quota}
        raise RuntimeError(f'Insufficient clean strict pairs: {missing}; {stats}')
    rng.shuffle(mixed)
    for i, p in enumerate(mixed):
        p['pair_id'] = f'train/controlled/Q/{i}'
        validate(p, layout, 'Q', 'controlled')
        assert pair_in_split(p, 'train', split_seed)
    assert len(mixed) == n
    assert len({pair_key(p) for p in mixed}) == n
    assert Counter(q_transition(p, layout) for p in mixed) == quota
    return mixed, dict(stats), attempts


def model_filter(meta, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(meta['model'], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        meta['model'], torch_dtype=getattr(torch, meta['dtype'])
    ).to(device).eval()
    model.requires_grad_(False)
    ids = meta['answer_ids']
    assert len(ids) == 26

    def clean_filter(proposals, stats):
        encoded = []
        valid_indices = []
        results = [None] * len(proposals)
        for i, p in enumerate(proposals):
            b, s = [token_positions(tok, p[side]) for side in ('base', 'source')]
            if b['layout'] != meta['layout'] or s['layout'] != meta['layout']:
                stats['layout_rejected'] += 1
                continue
            assert answer_ids(tok, b) == ids and answer_ids(tok, s) == ids
            encoded.extend([b, s])
            valid_indices.append(i)
        if not encoded:
            return results
        with torch.no_grad():
            logits = final_logits(model, encoded, tok.pad_token_id, device)
            pred = logits[:, ids].argmax(-1).cpu().tolist()
            raw = logits.argmax(-1).cpu().tolist()
        for j, i in enumerate(valid_indices):
            p = proposals[i]
            bp, sp = LETTERS[pred[2*j]], LETTERS[pred[2*j+1]]
            okb = bp == p['base_values']['Y']
            oks = sp == p['source_values']['Y']
            if meta['strict_clean']:
                okb &= raw[2*j] == ids[LETTERS.index(p['base_values']['Y'])]
                oks &= raw[2*j+1] == ids[LETTERS.index(p['source_values']['Y'])]
            stats['evaluated'] += 1
            stats['clean_base'] += okb
            stats['clean_source'] += oks
            stats['clean_both'] += okb and oks
            if okb and oks:
                results[i] = (bp, sp)
        return results
    return clean_filter


def mix_dataset(args, clean_filter=None):
    src, dst = Path(args.dataset), Path(args.output)
    if dst.exists():
        raise FileExistsError(f'Refusing to overwrite {dst}')
    meta = json.loads((src / 'metadata.json').read_text())
    assert meta['schema'] == SCHEMA and len(meta['layout']) == 4
    assert len(meta['answer_ids']) == 26
    assert meta['split_policy'] == 'full_prompt_sha256_v1'
    source_hash = sha(src / 'metadata.json')
    train_key = 'train/controlled/Q.jsonl'
    seen = set()
    old_rows = None
    for key in meta['banks']:
        split, mode, file = key.split('/')
        rows = read_bank(src, meta, split, mode, Path(file).stem)
        seen.update(pair_key(p) for p in rows)
        if key == train_key:
            old_rows = rows
    assert old_rows is not None
    assert len(old_rows) == 800, 'Expected 800 baseline Q training pairs'
    assert 'q_transition_quota' in meta['banks'][train_key], 'Use the balanced dataset'
    if clean_filter is None:
        clean_filter = model_filter(meta, args.device)
    rows, stats, attempts = make_mixed_train(old_rows, meta, seen, clean_filter,
                                             args.seed, args.batch_size, args.max_candidates, args.strict_count)
    # Build a separate dataset only after successful generation.
    shutil.copytree(src, dst)
    path = dst / train_key
    with path.open('w') as f:
        for p in rows:
            f.write(json.dumps(p) + '\n')
    counts = Counter(p['q_style'] for p in rows)
    quota = q_transition_quota(len(rows), meta['split_seed'])
    style_transitions = {}
    for style in counts:
        c = Counter(q_transition(p, meta['layout']) for p in rows if p['q_style'] == style)
        style_transitions[style] = {t: c[t] for t in quota}
    info = dict(n=len(rows), sha256=sha(path),
                clean={'strict_new_candidates': stats, 'reused_clean_row_swap': counts['row_swap']},
                attempts=attempts, cf_changed_n=len(rows), cf_unchanged_n=0,
                variable_change_counts=dict(Counter(v for p in rows for v in p['changed'])),
                label_overlap_hist=dict(Counter(len(set(p['base']['labels']) & set(p['source']['labels'])) for p in rows)),
                identity_shortcut_agreement=sum(p['y_identity']==p['y_cf'] for p in rows)/len(rows),
                color_shortcut_agreement=sum(p['y_color']==p['y_cf'] for p in rows)/len(rows),
                option_content_shortcut_agreement=sum(p['y_option_content']==p['y_cf'] for p in rows)/len(rows),
                q_transition_quota=quota, q_transition_counts=quota,
                q_style_counts=dict(counts), q_style_transition_counts=style_transitions)
    meta['banks'][train_key] = info
    meta['q_training_mix'] = dict(source_metadata_sha256=source_hash, mix_seed=args.seed,
                                  row_swap=counts['row_swap'], strict_controlled=counts['strict_controlled'])
    (dst / 'metadata.json').write_text(json.dumps(meta, indent=2))
    prompts = {s: set() for s in ('train', 'cal', 'test')}
    for key in meta['banks']:
        split, mode, file = key.split('/')
        if key != train_key:
            assert sha(src / key) == sha(dst / key)
        for p in read_bank(dst, meta, split, mode, Path(file).stem):
            for side in ('base', 'source'):
                prompts[split].add(render(p[side])[0])
    for a, b in itertools.combinations(prompts, 2):
        assert not prompts[a] & prompts[b]
    print('Q training mix:', dict(counts), flush=True)
    print('Q transitions per style:', style_transitions, flush=True)
    print('All other banks unchanged; no cross-split prompt overlap.', flush=True)
    print('Saved:', dst, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', default='data_relative_4objects_v4_balanced_seed0')
    p.add_argument('--output', required=True)
    p.add_argument('--strict-count', type=int, choices=[400, 800], default=400,
                   help='400: mixed 50/50; 800: strict-controlled only')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--max-candidates', type=int, default=500000)
    args = p.parse_args()
    assert args.batch_size > 0 and args.max_candidates > 0
    mix_dataset(args)


if __name__ == '__main__':
    main()
