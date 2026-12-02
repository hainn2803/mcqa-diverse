#!/usr/bin/env python3
"""Evaluate existing four-object Q SDAS checkpoints on one shared strict test bank."""
import argparse
import itertools
import json
import random
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch
from mcqa_relative_dataset import (
    SCHEMA, COLORS, LETTERS, candidate, validate, pair_in_split, q_transition,
    q_transition_quota, render, read_bank, token_positions, answer_ids, final_logits, sha,
)
from mcqa_relative_sdas import prepare, cache_source, evaluate, write_csv, save_json


def make_strict_test(meta, n, seed, batch_size, max_candidates, clean_filter, seen):
    rng = random.Random(seed)
    groups = list(itertools.combinations(COLORS, 4))
    layout, split_seed = meta['layout'], meta['split_seed']
    quota = q_transition_quota(n, split_seed)
    counts = Counter()
    rows = []
    attempts = 0
    while len(rows) < n and attempts < max_candidates:
        proposals = []
        for _ in range(min(batch_size, max_candidates - attempts)):
            attempts += 1
            p = candidate(rng, rng.choice(groups), 'Q', 'controlled', layout,
                          q_style='strict_controlled')
            if p is None or not pair_in_split(p, 'test', split_seed):
                continue
            t = q_transition(p, layout)
            if counts[t] >= quota[t]:
                continue
            validate(p, layout, 'Q', 'controlled')
            key = tuple(sorted(render(p[s])[0] for s in ('base', 'source')))
            if key in seen:
                continue
            seen.add(key)
            proposals.append(p)
        if not proposals:
            continue
        for p, result in zip(proposals, clean_filter(proposals), strict=True):
            if result is None:
                continue
            t = q_transition(p, layout)
            if counts[t] >= quota[t]:
                continue
            p['base_pred'], p['source_pred'] = result
            assert p['base_pred'] == p['base_values']['Y']
            assert p['source_pred'] == p['source_values']['Y']
            p['pair_id'] = f'test/strict_controlled/Q/{len(rows)}'
            rows.append(p)
            counts[t] += 1
        if len(rows) == n:
            break
    if len(rows) != n or counts != quota:
        raise RuntimeError(f'Insufficient clean strict test pairs: {counts}; quota={quota}')
    rng.shuffle(rows)
    return rows, quota, attempts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, help='Original balanced four-object dataset')
    p.add_argument('--runs', nargs='+', required=True, help='Existing SDAS run directories')
    p.add_argument('--output', required=True)
    p.add_argument('--layer', type=int, default=8)
    p.add_argument('--seed', type=int, default=12345, help='New held-out bank seed')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--max-candidates', type=int, default=500000)
    args = p.parse_args()
    assert args.batch_size > 0 and args.max_candidates > 0
    ds, out = Path(args.dataset), Path(args.output)
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    meta = json.loads((ds / 'metadata.json').read_text())
    assert meta['schema'] == SCHEMA and len(meta['layout']) == 4
    assert meta['split_policy'] == 'full_prompt_sha256_v1'
    ids = meta['answer_ids']
    assert len(ids) == len(LETTERS) == 26
    row_rows = read_bank(ds, meta, 'test', 'controlled', 'Q')
    assert all(r.get('q_style', 'row_swap') == 'row_swap' for r in row_rows)
    seen = set()
    for key in meta['banks']:
        split, mode, file = key.split('/')
        for r in read_bank(ds, meta, split, mode, Path(file).stem):
            seen.add(tuple(sorted(render(r[s])[0] for s in ('base', 'source'))))
    checkpoints = []
    names = set()
    for run in map(Path, args.runs):
        path = run / 'trained_handles' / f'Q_L{args.layer}' / 'das.pt'
        if run.name in names:
            raise ValueError(f'Duplicate run name: {run.name}')
        names.add(run.name)
        ck = torch.load(path, map_location='cpu', weights_only=True)
        assert ck['variable'] == 'Q' and ck['layer'] == args.layer
        assert ck['model'] == meta['model'] and ck['signature']['dtype'] == meta['dtype']
        checkpoints.append((run.name, path, ck))

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(meta['model'], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        meta['model'], torch_dtype=getattr(torch, meta['dtype'])
    ).to(args.device).eval()
    model.requires_grad_(False)
    pad = tok.pad_token_id

    @torch.no_grad()
    def clean_filter(proposals):
        encoded, indices = [], []
        result = [None] * len(proposals)
        for i, pair in enumerate(proposals):
            b, s = [token_positions(tok, pair[k]) for k in ('base', 'source')]
            if b['layout'] != meta['layout'] or s['layout'] != meta['layout']:
                continue
            assert answer_ids(tok, b) == answer_ids(tok, s) == ids
            encoded.extend([b, s])
            indices.append(i)
        if not encoded:
            return result
        logits = final_logits(model, encoded, pad, args.device)
        preds = logits[:, ids].argmax(-1).cpu().tolist()
        raw = logits.argmax(-1).cpu().tolist()
        for j, i in enumerate(indices):
            pair = proposals[i]
            bp, sp = LETTERS[preds[2*j]], LETTERS[preds[2*j+1]]
            ok = bp == pair['base_values']['Y'] and sp == pair['source_values']['Y']
            if meta['strict_clean']:
                ok = ok and raw[2*j] == ids[LETTERS.index(bp)] and raw[2*j+1] == ids[LETTERS.index(sp)]
            if ok:
                result[i] = (bp, sp)
        return result

    print('Generating shared strict-controlled test bank...', flush=True)
    strict_rows, quota, attempts = make_strict_test(
        meta, len(row_rows), args.seed, args.batch_size, args.max_candidates, clean_filter, seen)
    assert Counter(q_transition(r, meta['layout']) for r in row_rows) == quota
    out.mkdir(parents=True)
    bank_path = out / 'strict_test_pairs.jsonl'
    with bank_path.open('w') as f:
        for row in strict_rows:
            f.write(json.dumps(row) + '\n')
    save_json(out / 'settings.json', dict(dataset=str(ds), dataset_sha256=sha(ds/'metadata.json'),
        strict_bank_sha256=sha(bank_path), seed=args.seed, layer=args.layer, n=len(strict_rows),
        transition_counts=quota, attempts=attempts, model=meta['model'], dtype=meta['dtype'],
        model_revision=getattr(model.config, '_commit_hash', None), answer_ids=ids,
        row_swap_bank_sha256=sha(ds/'test/controlled/Q.jsonl')))
    blocks = model.model.layers
    eval_args = SimpleNamespace(device=args.device, eval_batch_size=args.batch_size)
    summaries = {name: dict(run=name, checkpoint=str(path), checkpoint_sha256=sha(path),
                             best_epoch=ck['best_epoch'], cal_iia=ck['cal_iia'])
                 for name, path, ck in checkpoints}
    for mode, rows in [('strict', strict_rows), ('row_swap', row_rows)]:
        bank = prepare(rows, tok, meta['layout'], ids)
        cache = cache_source(model, blocks, bank, [args.layer], eval_args, pad)[args.layer]
        for name, path, ck in checkpoints:
            basis = ck['basis'].to(args.device)
            metrics, preds = evaluate(model, blocks[args.layer], bank, cache, basis,
                                      'Q', eval_args, pad, ids)
            if mode == 'strict':
                assert metrics['q_identity_disagree_n'] == 0
            folder = out / name
            folder.mkdir(exist_ok=True)
            write_csv(folder / f'{mode}_predictions.csv', preds)
            save_json(folder / f'{mode}_metrics.json', metrics)
            summaries[name][mode+'_iia'] = metrics['iia']
            summaries[name][mode+'_raw_iia'] = metrics['raw_iia']
            print(f'{name} | {mode}: IIA={metrics["iia"]:.4f} ({metrics["cf"]}/{metrics["n"]})', flush=True)
        del cache, bank
    write_csv(out / 'summary.csv', list(summaries.values()))
    print('Results:', out / 'summary.csv', flush=True)


if __name__ == '__main__':
    main()
