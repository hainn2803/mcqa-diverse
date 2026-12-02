#!/usr/bin/env python3
"""Independent SDAS layer sweep; model frozen, best epoch chosen on controlled cal only.
Object handles share a single H x dim basis across the two swapped context tokens.
AP uses a single 4H x dim basis on the flattened four option-color vectors.
"""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from mcqa_relative_dataset_3objects import (
    SCHEMA, VARS, OBJECT_VARS, LETTERS, read_bank, token_positions, answer_ids,
    final_logits,
)


def batches(n, size, order=None):
    order = list(range(n)) if order is None else order
    for i in range(0, n, size):
        yield order[i:i+size]


def stable_seed(*parts):
    return int(hashlib.sha256(repr(parts).encode()).hexdigest()[:8], 16)


def hidden(out):
    return out[0] if isinstance(out, tuple) else out


def prepare(rows, tokenizer, layout, ids, object_position="object"):
    result = []
    for p in rows:
        b = token_positions(tokenizer, p['base'])
        s = token_positions(tokenizer, p['source'])
        assert b['layout'] == s['layout'] == layout
        assert answer_ids(tokenizer, b) == answer_ids(tokenizer, s) == ids
        keys = [f'AP{i}' for i in range(4)] if p['variable'] == 'AP' else p['intervention']
        if p['variable'] in OBJECT_VARS and object_position == 'color':
            keys = ['C'+k[1:] for k in keys]
        for x in (b, s):
            x['patch_positions'] = [x['positions'][k] for k in keys]
        result.append(dict(pair=p, base=b, source=s))
    return result


def positions(examples, device):
    return torch.tensor([x['patch_positions'] for x in examples], device=device)


@torch.no_grad()
def cache_source(model, blocks, bank, layers, args, pad):
    # One pass through the model per source batch; capture all requested layers.
    cache = {l: [] for l in layers}
    for ix in batches(len(bank), args.eval_batch_size):
        examples = [bank[i]['source'] for i in ix]
        pos = positions(examples, args.device)
        row = torch.arange(len(ix), device=args.device)[:, None]
        hooks = []
        def make_hook(layer):
            def hook(module, inputs, out):
                cache[layer].append(hidden(out)[row, pos].detach().cpu())
            return hook
        try:
            for l in layers:
                hooks.append(blocks[l].register_forward_hook(make_hook(l)))
            # Avoid computing the full-vocabulary logits for every sequence position.
            from mcqa_relative_dataset_3objects import collate
            x, mask, _ = collate(examples, pad, args.device)
            model.model(input_ids=x, attention_mask=mask, use_cache=False, return_dict=True)
        finally:
            for h in hooks:
                h.remove()
    return {l: torch.cat(chunks) for l, chunks in cache.items()}


class Subspace(nn.Module):
    def __init__(self, size, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.linalg.qr(torch.randn(size, dim), mode='reduced').Q)

    def basis(self):
        return torch.linalg.qr(self.weight, mode='reduced').Q


def project(base, donor, basis, var):
    shape = base.shape
    x, d = base.float(), donor.float()
    if var == 'AP':
        x = x.flatten(1)
        d = d.flatten(1)
    # For O swaps, the same basis is applied independently to both tokens.
    result = x + ((d - x) @ basis) @ basis.T
    return result.reshape(shape).to(base.dtype)


def forward_patch(model, block, bank, ix, cache, basis, var, args, pad):
    examples = [bank[i]['base'] for i in ix]
    pos = positions(examples, args.device)
    row = torch.arange(len(ix), device=args.device)[:, None]
    donor = cache[ix].to(args.device)
    def hook(module, inputs, out):
        h = hidden(out)
        changed = h.clone()
        changed[row, pos] = project(h[row, pos], donor, basis, var)
        return (changed, *out[1:]) if isinstance(out, tuple) else changed
    h = block.register_forward_hook(hook)
    try:
        return final_logits(model, examples, pad, args.device)
    finally:
        h.remove()


@torch.no_grad()
def evaluate(model, block, bank, cache, basis, var, args, pad, ids):
    counts = dict(n=0, cf=0, raw_cf=0, base=0, source=0, identity=0, color=0,
                  cf_changed_n=0, cf_changed_correct=0, cf_unchanged_n=0, cf_unchanged_correct=0,
                  q_identity_disagree_n=0, q_identity_disagree_cf=0, q_identity_disagree_identity=0,
                  q_same_query_n=0, q_same_query_cf=0, q_identity_color_base_distinct_n=0,
                  q_identity_color_base_distinct_cf=0)
    counts.update(option_content=0, option_content_source_label=0, option_disagree_n=0, option_disagree_cf=0, option_disagree_shortcut=0, invalid_label=0)
    preds = []
    for ix in batches(len(bank), args.eval_batch_size):
        logits = forward_patch(model, block, bank, ix, cache, basis, var, args, pad)
        restricted = logits[:, ids].argmax(-1).cpu().tolist()
        raw = logits.argmax(-1).cpu().tolist()
        for j, i in enumerate(ix):
            p = bank[i]['pair']
            pred = LETTERS[restricted[j]]
            cf, base, source = p['y_cf'], p['base_values']['Y'], p['source_values']['Y']
            counts['n'] += 1
            group = 'cf_changed' if cf != base else 'cf_unchanged'
            counts[group+'_n'] += 1
            counts[group+'_correct'] += pred == cf
            counts['cf'] += pred == cf
            counts['raw_cf'] += raw[j] == ids[LETTERS.index(cf)]
            counts['base'] += pred == base
            counts['source'] += pred == source
            counts['identity'] += pred == p['y_identity']
            counts['color'] += pred == p['y_color']
            counts['option_content'] += pred == p['y_option_content']
            counts['option_content_source_label'] += pred == p['y_option_content_source_label']
            counts['invalid_label'] += pred not in p['base']['labels']
            if cf != p['y_option_content']:
                counts['option_disagree_n'] += 1
                counts['option_disagree_cf'] += pred == cf
                counts['option_disagree_shortcut'] += pred == p['y_option_content']
            if var == 'Q':
                if cf != p['y_identity']:
                    counts['q_identity_disagree_n'] += 1
                    counts['q_identity_disagree_cf'] += pred == cf
                    counts['q_identity_disagree_identity'] += pred == p['y_identity']
                if p['base']['query'] == p['source']['query']:
                    counts['q_same_query_n'] += 1
                    counts['q_same_query_cf'] += pred == cf
                if len({cf, p['y_identity'], p['y_color'], base}) == 4:
                    counts['q_identity_color_base_distinct_n'] += 1
                    counts['q_identity_color_base_distinct_cf'] += pred == cf
            preds.append(dict(pair_id=p['pair_id'], Y_base=base, Y_source=source, Y_cf=cf,
                              Y_identity=p['y_identity'], Y_color=p['y_color'], Y_pred=pred,
                              Y_option_content=p['y_option_content'], Y_option_content_source_label=p['y_option_content_source_label'],
                              raw_id=raw[j], is_cf=int(pred == cf), cf_changed=int(cf != base),
                              changed_variables=' '.join(p['changed']),
                              intervention=' '.join(p['intervention'])))
    n = counts['n']
    m = dict(counts, iia=counts['cf']/n, raw_iia=counts['raw_cf']/n,
             base_retention=counts['base']/n, source_retention=counts['source']/n,
             identity_acc=counts['identity']/n, color_acc=counts['color']/n,
             option_content_acc=counts['option_content']/n, option_content_source_label_acc=counts['option_content_source_label']/n,
             invalid_label_rate=counts['invalid_label']/n,
             option_disagree_iia=counts['option_disagree_cf']/counts['option_disagree_n'] if counts['option_disagree_n'] else None)
    for group in ('cf_changed', 'cf_unchanged'):
        size = counts[group+'_n']
        m[group+'_iia'] = counts[group+'_correct']/size if size else None
    assert counts['cf_changed_n'] + counts['cf_unchanged_n'] == n
    assert counts['cf_changed_correct'] + counts['cf_unchanged_correct'] == counts['cf']
    for group, metrics in [('q_identity_disagree', ['cf', 'identity']),
                           ('q_same_query', ['cf']), ('q_identity_color_base_distinct', ['cf'])]:
        size = counts[group+'_n']
        for metric in metrics:
            m[group+'_'+metric+'_acc'] = counts[group+'_'+metric]/size if size else None
    return m, preds


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def save_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def train_one(model, blocks, layer, var, banks, caches, args, pad, ids, signature, folder):
    torch.manual_seed(stable_seed(args.seed, var, layer, 'alignment'))
    size = model.config.hidden_size * (4 if var == 'AP' else 1)
    align = Subspace(size, args.dim).to(args.device)
    opt = torch.optim.Adam(align.parameters(), lr=args.lr)
    best, best_basis, best_epoch, best_cal = -1., None, None, None
    history = []; start = 1
    folder.mkdir(parents=True, exist_ok=True)
    progress = folder/'progress.pt'
    if progress.exists():
        state = torch.load(progress, map_location='cpu', weights_only=True)
        if state['signature'] != signature:
            raise ValueError(f'Progress signature mismatch: {progress}')
        align.load_state_dict(state['alignment']); opt.load_state_dict(state['optimizer'])
        best, best_basis, best_epoch, best_cal = state['best'], state['best_basis'], state['best_epoch'], state['best_cal']
        history = state['history']; start = state['epoch'] + 1
        print('[RESUME EPOCH]', var, layer, start, flush=True)
    for epoch in range(start, args.epochs + 1):
        order = list(range(len(banks['train'])))
        random.Random(stable_seed(args.seed, var, epoch)).shuffle(order)
        total = 0.
        for ix in batches(len(order), args.train_batch_size, order):
            opt.zero_grad(set_to_none=True)
            basis = align.basis()
            logits = forward_patch(model, blocks[layer], banks['train'], ix,
                                   caches['train'][layer], basis, var, args, pad)
            target = torch.tensor([LETTERS.index(banks['train'][i]['pair']['y_cf']) for i in ix], device=args.device)
            if args.loss == 'full_vocab':
                target = torch.tensor(ids, device=args.device)[target]
            else:
                logits = logits[:, ids]
            loss = F.cross_entropy(logits, target)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss: {var} L{layer} epoch {epoch}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(align.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += loss.item()*len(ix)
        with torch.no_grad():
            basis = align.basis().detach()
        cal, _ = evaluate(model, blocks[layer], banks['cal'], caches['cal'][layer], basis, var, args, pad, ids)
        h = dict(epoch=epoch, train_loss=total/len(order), cal_iia=cal['iia'], cal_raw_iia=cal['raw_iia'])
        history.append(h)
        print(f'{var} L{layer} epoch {epoch}: loss={h["train_loss"]:.4f} cal_iia={cal["iia"]:.4f}', flush=True)
        if cal['iia'] > best:
            best, best_basis, best_epoch, best_cal = cal['iia'], basis.cpu().clone(), epoch, cal
        tmp = progress.with_suffix('.tmp')
        torch.save(dict(signature=signature, epoch=epoch, alignment=align.state_dict(), optimizer=opt.state_dict(),
                        best=best, best_basis=best_basis, best_epoch=best_epoch, best_cal=best_cal, history=history), tmp)
        tmp.replace(progress)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = dict(signature=signature, variable=var, position=(['AP0','AP1','AP2','AP3'] if var == 'AP' else
                      'dynamic_two_context_object_tokens' if var in OBJECT_VARS else 'question_object' if var == 'Q' else 'last_token'),
                      basis=best_basis, layer=layer, dim=args.dim, model=args.model, seed=args.seed,
                      best_epoch=best_epoch, cal_iia=best, cal_metrics=best_cal)
    tmp = folder/'das.pt.tmp'
    torch.save(checkpoint, tmp)
    tmp.replace(folder/'das.pt')
    write_csv(folder/'history.csv', history)
    progress.unlink(missing_ok=True)
    return checkpoint


def summary_row(var, layer, ckpt, tests):
    row = dict(variable=var, layer=layer, seed=ckpt['seed'], best_epoch=ckpt['best_epoch'], cal_iia=ckpt['cal_iia'])
    for mode, m in tests.items():
        row[mode+'_iia'] = m['iia']
        row[mode+'_raw_iia'] = m['raw_iia']
        row[mode+'_base_retention'] = m['base_retention']
        for key in ('identity_acc','color_acc','option_content_acc','option_content_source_label_acc','invalid_label_rate','option_disagree_iia'):
            row[mode+'_'+key] = m[key]
        for group in ('cf_changed', 'cf_unchanged'):
            row[mode+'_'+group+'_n'] = m[group+'_n']
            row[mode+'_'+group+'_iia'] = m[group+'_iia']
        if var == 'Q':
            row[mode+'_identity_disagree_n'] = m['q_identity_disagree_n']
            row[mode+'_identity_disagree_iia'] = m['q_identity_disagree_cf_acc']
    return row


def write_summary(output, margin, plot=True):
    rows = []
    for file in output.glob('trained_handles/*/metrics.json'):
        rows.append(json.loads(file.read_text())['summary'])
    if not rows:
        return
    rows.sort(key=lambda r: (VARS.index(r['variable']), r['layer']))
    write_csv(output/'summary.csv', rows)
    selected = {}
    for var in VARS:
        scores = [r for r in rows if r['variable'] == var]
        if scores:
            best = max(r['cal_iia'] for r in scores)
            selected[var] = dict(best_cal_iia=best, layers=[r['layer'] for r in scores if r['cal_iia'] >= best-margin-1e-9],
                                 completed_layers=[r['layer'] for r in scores])
    save_json(output/'promising_layers.json', selected)
    if not plot:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    layers = sorted({r['layer'] for r in rows})
    for metric in ['cal_iia', 'controlled_iia', 'sensitive_iia', 'sensitive_cf_changed_iia', 'invariance_iia']:
        scores = {(r['variable'], r['layer']): r.get(metric, np.nan) for r in rows}
        matrix = np.array([[scores.get((v, l), np.nan) for l in layers] for v in VARS])
        fig, ax = plt.subplots(figsize=(max(8, .55*len(layers)), 4.2))
        im = ax.imshow(matrix, vmin=0, vmax=1, aspect='auto', cmap='viridis')
        ax.set_xticks(range(len(layers)), layers)
        ax.set_yticks(range(len(VARS)), VARS)
        ax.set_xlabel('Decoder block index (resid_post)')
        ax.set_title('Three-object SDAS | '+metric)
        for i in range(len(VARS)):
            for j in range(len(layers)):
                val = matrix[i,j]
                if np.isfinite(val):
                    ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=7,
                            color='white' if val < .55 else 'black')
        fig.colorbar(im, ax=ax); fig.tight_layout()
        fig.savefig(output/(metric+'.png'), dpi=180); plt.close(fig)


def run(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dataset = Path(args.dataset)
    meta = json.loads((dataset/'metadata.json').read_text())
    assert meta['schema'] == SCHEMA and meta['model'] == args.model and meta['dtype'] == args.dtype
    ids, layout = meta['answer_ids'], meta['layout']
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad = tok.pad_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype)).to(args.device).eval()
    model.requires_grad_(False)
    blocks = model.model.layers
    layers = list(range(len(blocks))) if args.layers is None else sorted(set(args.layers))
    assert layers and min(layers) >= 0 and max(layers) < len(blocks)
    assert 0 < args.dim <= model.config.hidden_size
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    common = dict(schema='relative_sdas_v4', dataset_sha256=hashlib.sha256((dataset/'metadata.json').read_bytes()).hexdigest(),
                  model=args.model, dtype=args.dtype, dim=args.dim, epochs=args.epochs, lr=args.lr,
                  loss=args.loss, seed=args.seed, train_batch_size=args.train_batch_size, eval_batch_size=args.eval_batch_size)
    config_path = output/'settings.json'
    if config_path.exists() and json.loads(config_path.read_text()) != common:
        raise ValueError('Output settings changed; use a new output directory')
    save_json(config_path, common)
    for var in args.variables:
        spec = dict(train=('train','controlled'), cal=('cal','controlled'), controlled=('test','controlled'),
                    sensitive=('test','sensitive'), invariance=('test','invariance'))
        if var in ('Q','AP'):
            spec['diagnostic'] = ('test','diagnostic')
        pending = []
        for layer in layers:
            folder = output/'trained_handles'/f'{var}_L{layer}'
            sig = dict(common, variable=var, layer=layer)
            if (folder/'metrics.json').exists() and (folder/'das.pt').exists():
                ck = torch.load(folder/'das.pt', map_location='cpu', weights_only=True)
                if ck['signature'] != sig:
                    raise ValueError(f'Incompatible checkpoint {folder}')
                print(f'[RESUME] {var} L{layer}', flush=True)
            else:
                pending.append(layer)
        if not pending:
            continue
        banks = {}
        for mode, (split, kind) in spec.items():
            banks[mode] = prepare(read_bank(dataset, meta, split, kind, var), tok, layout, ids)
        caches = {}
        for mode, bank in banks.items():
            print(f'Caching {var} {mode}: {len(bank)} pairs, {len(pending)} layers', flush=True)
            caches[mode] = cache_source(model, blocks, bank, pending, args, pad)
        for layer in pending:
            folder = output/'trained_handles'/f'{var}_L{layer}'
            sig = dict(common, variable=var, layer=layer)
            if (folder/'das.pt').exists():
                ck = torch.load(folder/'das.pt', map_location='cpu', weights_only=True)
                if ck['signature'] != sig:
                    raise ValueError(f'Incompatible checkpoint {folder}')
            else:
                ck = train_one(model, blocks, layer, var, banks, caches, args, pad, ids, sig, folder)
            basis = ck['basis'].to(args.device)
            tests = {}
            for mode in spec:
                if mode in ('train', 'cal'):
                    continue
                tests[mode], preds = evaluate(model, blocks[layer], banks[mode], caches[mode][layer],
                                              basis, var, args, pad, ids)
                write_csv(folder/(mode+'_predictions.csv'), preds)
            row = summary_row(var, layer, ck, tests)
            save_json(folder/'metrics.json', dict(summary=row, cal=ck['cal_metrics'], test=tests))
            write_summary(output, args.margin, plot=False)
            print('Completed:', row, flush=True)
        del caches, banks
        write_summary(output, args.margin)
    write_summary(output, args.margin)
    print('Results:', output, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True)
    p.add_argument('--output', default='results_relative_3objects_v4_full_balanced_sdas_seed0')
    p.add_argument('--model', default='meta-llama/Llama-3.1-8B')
    p.add_argument('--dtype', choices=['bfloat16','float16','float32'], default='bfloat16')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--variables', nargs='+', choices=VARS, default=list(VARS))
    p.add_argument('--layers', nargs='+', type=int, default=None, help='Default: all decoder blocks')
    p.add_argument('--dim', type=int, default=128)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--lr', type=float, default=.01)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--train-batch-size', type=int, default=8)
    p.add_argument('--eval-batch-size', type=int, default=16)
    p.add_argument('--loss', choices=['full_vocab','choices'], default='full_vocab')
    p.add_argument('--margin', type=float, default=.05)
    args = p.parse_args()
    assert min(args.epochs, args.train_batch_size, args.eval_batch_size) > 0
    assert 0 <= args.margin <= 1 and args.lr > 0
    run(args)


if __name__ == '__main__':
    main()
