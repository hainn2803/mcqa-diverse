#!/usr/bin/env python3
"""Full-vector residual-stream patching on saved controlled calibration banks."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from mcqa_relative_dataset import SCHEMA, VARS, OBJECT_VARS, LETTERS, read_bank, final_logits, bank_vars
from mcqa_relative_sdas import prepare, batches, positions, hidden, cache_source, write_csv, save_json


@torch.no_grad()
def sweep_bank(model, bank, layers, args, pad, ids, path):
    blocks = model.model.layers
    counts = {l: dict(n=0, cf=0, raw_cf=0, base=0, source=0, identity=0, color=0, option_content=0, option_content_source_label=0, invalid_label=0) for l in layers}
    fields = ['pair_id','layer','base_positions','source_positions','Y_base','Y_source',
              'Y_cf','Y_pred','raw_id','is_cf','raw_is_cf','Y_identity','Y_color','Y_option_content','Y_option_content_source_label']
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for ix in batches(len(bank), args.eval_batch_size):
            chunk = [bank[i] for i in ix]
            # Cache only the current source batch, across all layers.
            cache = cache_source(model, blocks, chunk, layers, args, pad)
            base = [p['base'] for p in chunk]
            pos = positions(base, args.device)
            row = torch.arange(len(chunk), device=args.device)[:, None]
            for layer in layers:
                donor = cache[layer].to(args.device)
                def hook(module, inputs, out):
                    h = hidden(out).clone()
                    h[row, pos] = donor.to(h.dtype)
                    return (h, *out[1:]) if isinstance(out, tuple) else h
                handle = blocks[layer].register_forward_hook(hook)
                try:
                    logits = final_logits(model, base, pad, args.device)
                finally:
                    handle.remove()
                restricted = logits[:, ids].argmax(-1).cpu().tolist()
                raw = logits.argmax(-1).cpu().tolist()
                c = counts[layer]
                for k, ex in enumerate(chunk):
                    p = ex['pair']
                    pred = LETTERS[restricted[k]]
                    yb, ys, cf = p['base_values']['Y'], p['source_values']['Y'], p['y_cf']
                    hit = pred == cf
                    raw_hit = raw[k] == ids[LETTERS.index(cf)]
                    c['n'] += 1
                    c['cf'] += hit
                    c['raw_cf'] += raw_hit
                    c['base'] += pred == yb
                    c['source'] += pred == ys
                    c['identity'] += pred == p['y_identity']
                    c['color'] += pred == p['y_color']
                    c['option_content'] += pred == p['y_option_content']
                    c['option_content_source_label'] += pred == p['y_option_content_source_label']
                    c['invalid_label'] += pred not in p['base']['labels']
                    writer.writerow(dict(pair_id=p['pair_id'], layer=layer,
                        base_positions=ex['base']['patch_positions'], source_positions=ex['source']['patch_positions'],
                        Y_base=yb,Y_source=ys,Y_cf=cf,Y_pred=pred,raw_id=raw[k],is_cf=int(hit),
                        raw_is_cf=int(raw_hit),Y_identity=p['y_identity'],Y_color=p['y_color'],
                        Y_option_content=p['y_option_content'],Y_option_content_source_label=p['y_option_content_source_label']))
            f.flush()
            print(f'  {ix[-1]+1}/{len(bank)} pairs', flush=True)
    rows = []
    for l in layers:
        c = counts[l]; n = c['n']
        assert n == len(bank) and n > 0
        rows.append(dict(layer=l, n=n, cal_iia=c['cf']/n, cal_raw_iia=c['raw_cf']/n,
                         base_retention=c['base']/n, source_retention=c['source']/n,
                         identity_acc=c['identity']/n, color_acc=c['color']/n,
                         option_content_acc=c['option_content']/n, option_content_source_label_acc=c['option_content_source_label']/n,
                         invalid_label_rate=c['invalid_label']/n, n_cf=c['cf'], n_raw_cf=c['raw_cf']))
    return rows


def summarize(output, margin, mode='controlled'):
    rows = []
    for var in VARS:
        p = output/var/'metrics.json'
        if p.exists():
            rows.extend(json.loads(p.read_text()))
    if not rows:
        return
    rows.sort(key=lambda x: (VARS.index(x['variable']), x['layer']))
    write_csv(output/'full_vector_iia.csv', rows)
    selected = {}
    for var in VARS:
        scores = [r for r in rows if r['variable'] == var]
        if not scores:
            continue
        best = max(r['cal_iia'] for r in scores)
        selected[var] = dict(best_cal_iia=best, layers=[r['layer'] for r in scores if best > 0 and r['cal_iia'] >= best-margin-1e-9],
                             completed_layers=[r['layer'] for r in scores])
    save_json(output/'full_vector_candidates.json', selected)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    layers = sorted({r['layer'] for r in rows})
    variables = [v for v in VARS if v in selected]
    lookup = {(r['variable'],r['layer']):r['cal_iia'] for r in rows}
    matrix = np.array([[lookup.get((v,l),np.nan) for l in layers] for v in variables])
    fig, ax = plt.subplots(figsize=(max(8,.55*len(layers)), max(2.7,.6*len(variables)+1.5)))
    im = ax.imshow(matrix, aspect='auto', cmap='viridis', vmin=0,vmax=1)
    ax.set_xticks(range(len(layers)), layers); ax.set_yticks(range(len(variables)), variables)
    ax.set_xlabel('Decoder block index (resid_post)'); ax.set_title('Full-vector patching | '+mode+' calibration IIA')
    for i,v in enumerate(variables):
        for j,l in enumerate(layers):
            val = matrix[i,j]
            if np.isfinite(val):
                ax.text(j,i,f'{val:.2f}',ha='center',va='center',fontsize=7,color='white' if val<.55 else 'black')
    fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(output/'cal_iia.png',dpi=180); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True)
    p.add_argument('--output',default='results_relative_4objects_v4_full_vector_seed0')
    p.add_argument('--mode',choices=['controlled','diagnostic'],default='controlled')
    p.add_argument('--object-position', choices=['object','color'], default='object', help='Color token is an alternate binding diagnostic, not the original object intervention')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--eval-batch-size','--batch-size',type=int,default=16)
    p.add_argument('--layers',nargs='+',type=int)
    p.add_argument('--variables',nargs='+',choices=VARS,default=None)
    p.add_argument('--margin',type=float,default=.05)
    args = p.parse_args()
    if args.eval_batch_size < 1 or not 0 <= args.margin <= 1:
        p.error('Invalid batch size or margin')
    if args.variables is None:
        args.variables = list(bank_vars(args.mode))
    if not set(args.variables) <= set(bank_vars(args.mode)):
        p.error('Variables not available for this mode')
    dataset = Path(args.dataset); meta_path = dataset/'metadata.json'
    meta = json.loads(meta_path.read_text())
    if meta['schema'] != SCHEMA:
        raise ValueError('Incompatible dataset schema')
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(meta['model'],use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(meta['model'],torch_dtype=getattr(torch,meta['dtype'])).to(args.device).eval()
    model.requires_grad_(False)
    n = len(model.model.layers)
    layers = list(range(n)) if args.layers is None else sorted(set(args.layers))
    if not layers or min(layers)<0 or max(layers)>=n:
        p.error(f'Layers must be between 0 and {n-1}')
    output = Path(args.output); output.mkdir(parents=True,exist_ok=True)
    settings = dict(dataset_sha256=hashlib.sha256(meta_path.read_bytes()).hexdigest(), model=meta['model'], dtype=meta['dtype'], layers=layers, eval_batch_size=args.eval_batch_size, margin=args.margin, split='cal', mode=args.mode, object_position=args.object_position, intervention='full_vector_resid_post')
    path = output/'settings.json'
    if path.exists() and json.loads(path.read_text()) != settings:
        raise ValueError('Settings changed; choose a new output folder')
    save_json(path,settings)
    for var in args.variables:
        folder = output/var; folder.mkdir(exist_ok=True)
        rows = read_bank(dataset,meta,'cal',args.mode,var)
        if (folder/'metrics.json').exists():
            print('[RESUME]',var,flush=True); continue
        bank = prepare(rows,tok,meta['layout'],meta['answer_ids'],args.object_position)
        print(f'{var}: {len(bank)} pairs | {len(layers)} layers',flush=True)
        scores = sweep_bank(model,bank,layers,args,tok.pad_token_id,meta['answer_ids'],folder/'predictions.csv')
        scores = [dict(variable=var,**r) for r in scores]
        save_json(folder/'metrics.json',scores)
        summarize(output,args.margin,args.mode)
        print('Best:',max(scores,key=lambda r:r['cal_iia']),flush=True)
    summarize(output,args.margin,args.mode)
    print('Results:',output,flush=True)


if __name__ == '__main__':
    main()
