#!/usr/bin/env python3
"""Fixed-configuration GDAS for three-object MCQA v4; requires v4 dataset/SDAS/IF modules."""
import argparse
import json
import random
from pathlib import Path
import torch
from torch.nn import functional as F
from mcqa_dataset_3objects import VARS, OBJECT_VARS, LETTERS, SCHEMA, read_bank, final_logits, sha
from mcqa_sdas_3objects import Subspace, batches, stable_seed, hidden, project, prepare, cache_source, save_json, write_csv
from mcqa_if_3objects import (DESC, MODES, keys, ordered, load_handle, factual_pool, fit_readout,
                              projected, label_tensor, evaluate_bank, y_ok)

DEFAULT_CONFIG = dict.fromkeys(OBJECT_VARS, 2)
DEFAULT_CONFIG.update(Q=8, AP=11, AT=26)


def forward(model, examples, handles, capture, patches, device, pad, rows):
    """Differentiable version of IF forward. Do NOT detach captured mediators."""
    active = set(capture) | set(patches)
    pos = {}
    for v in active:
        pos[v] = torch.tensor([[ex['positions'][k] for k in keys(v, rows[i])]
                               for i, ex in enumerate(examples)], device=device)
    ix = torch.arange(len(examples), device=device)[:, None]
    states, hooks = {}, []
    def hook_for(layer):
        def hook(module, inp, out):
            h = hidden(out)
            for v in VARS:
                if v in patches and handles[v]['layer'] == layer:
                    updated = h.clone()
                    updated[ix, pos[v]] = project(h[ix, pos[v]], patches[v], handles[v]['basis'], v)
                    h = updated
            for v in capture:
                if handles[v]['layer'] == layer:
                    states[v] = h[ix, pos[v]]
            return (h, *out[1:]) if isinstance(out, tuple) else h
        return hook
    try:
        for l in sorted({handles[v]['layer'] for v in active}):
            hooks.append(model.model.layers[l].register_forward_hook(hook_for(l)))
        logits = final_logits(model, examples, pad, device)
    finally:
        for hook in hooks:
            hook.remove()
    return logits, states


def loss_y(logits, target, ids, loss_mode):
    if loss_mode == 'full_vocab':
        target = torch.tensor(ids, device=logits.device)[target]
    else:
        logits = logits[:, ids]
    return F.cross_entropy(logits, target)


METHOD_WEIGHTS = {
    'original': '22-0022-000022',
    'readout': '02-0202-020202',
    'full': '22-2222-222222',
}


def validate_weights(weights):
    weights = METHOD_WEIGHTS.get(weights, weights)
    parts = weights.split('-')
    if len(parts) == 3 and [len(p) for p in parts] == [2, 4, 6] and all(c in '0123456789' for p in parts for c in p):
        return weights
    # Preserve the original six-digit CLI (nearest-to-farthest prefix).
    if len(weights) == 6 and all(c in '0123456789' for c in weights):
        return weights
    raise ValueError('Use original/readout/full or AP-Q-O weights (2-4-6 digits)')


def active_weights(var, weights):
    weights = validate_weights(weights)
    desc = DESC[var]
    if not desc:
        return {}
    if '-' in weights:
        # User convention: AP: AT; Q: AT, AP; O: AT, AP, Q.
        group = weights.split('-')[len(desc)-1]
        desc = tuple(reversed(desc))
    else:
        group = weights
    result = {}
    for i, d in enumerate(desc):
        wm, wr = int(group[2*i]), int(group[2*i+1])
        if wm or wr:
            result[d] = (wm, wr)
    # Keep forward/loss ordering unchanged (nearest-to-farthest).
    return {d: result[d] for d in DESC[var] if d in result}


def batch_loss(model, bank, ix, donor, handles, var, weights, meta, args, pad, backward):
    items = [bank[i] for i in ix]
    rows = [p['pair'] for p in items]
    base = [p['base'] for p in items]
    ids = meta['answer_ids']
    ys = [p['y_cf'] for p in rows]
    target = torch.tensor([LETTERS.index(y) for y in ys], device=args.device)
    logits, states = forward(model, base, handles, tuple(weights), {var: donor}, args.device, pad, rows)
    loss = loss_y(logits, target, ids, args.loss)
    total = float(loss.detach())
    acc = {'direct_iia': y_ok(logits, ys, ids)}
    grads = {}
    for d, (wm, wr) in weights.items():
        h = handles[d]
        if wr:
            readout = projected(states[d], h, d) @ h['readout']['W'].T + h['readout']['b']
            labels = label_tensor(rows, d, 'targets', meta['layout'], args.device, rows)
            rloss = F.cross_entropy(readout, labels)
            loss = loss + wr * rloss
            total += wr * float(rloss.detach())
            acc[f'{d}_after_{var}'] = readout.argmax(-1) == labels
        if wm:
            # Compute replay gradient wrt its donor separately; propagate it through
            # the original upstream forward below (exact chain rule, no stop-gradient).
            with torch.set_grad_enabled(backward):
                leaf = states[d].detach().requires_grad_(backward)
                replay, _ = forward(model, base, handles, (), {d: leaf}, args.device, pad, rows)
                mloss = loss_y(replay, target, ids, args.loss)
                total += wm * float(mloss.detach())
                acc[f'Y_via_{d}_replay'] = y_ok(replay, ys, ids)
                if backward:
                    grads[d] = torch.autograd.grad(wm * mloss, leaf)[0]
            del replay, mloss, leaf
    if not torch.isfinite(loss) or not torch.isfinite(torch.tensor(total)):
        raise RuntimeError('Nonfinite GDAS loss')
    if backward:
        torch.autograd.backward([loss, *[states[d] for d in grads]], [None, *grads.values()])
    return total, {k: int(v.sum()) for k, v in acc.items()}


def save_torch(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp'); torch.save(value, tmp); tmp.replace(path)


def train_one(model, var, handles, banks, meta, args, pad, signature, folder):
    layer = handles[var]['layer']
    path = folder/'das.pt'
    if path.exists():
        ck = torch.load(path, map_location='cpu', weights_only=True)
        if ck['signature'] != signature: print("[WARNING: IGNORED]", f'Checkpoint mismatch: {path}', flush=True)
        print('[RESUME]', path, flush=True)
        return ck
    torch.manual_seed(stable_seed(args.seed, var, layer, 'alignment'))
    size = model.config.hidden_size * (4 if var == 'AP' else 1)
    align = Subspace(size, args.dim).to(args.device)
    if args.init == 'sdas':
        with torch.no_grad(): align.weight.copy_(handles[var]['basis'])
    opt = torch.optim.Adam(align.parameters(), lr=args.lr)
    weights = active_weights(var, args.weights)
    caches = {}
    for split in ('train', 'cal'):
        caches[split] = cache_source(model, model.model.layers, banks[split], [layer], args, pad)[layer]
    best = -1.; history = []; ck = None; start = 1
    progress = folder/'progress.pt'
    if progress.exists():
        state = torch.load(progress, map_location='cpu', weights_only=True)
        if state['signature'] != signature:
            print("[WARNING: IGNORED]", f'Progress signature mismatch: {progress}', flush=True)
        align.load_state_dict(state['alignment']); opt.load_state_dict(state['optimizer'])
        best, history, ck = state['best'], state['history'], state['best_checkpoint']
        start = state['epoch'] + 1
        print('[RESUME EPOCH]', var, layer, start, flush=True)
    for epoch in range(start, args.epochs+1):
        order = list(range(len(banks['train'])))
        random.Random(stable_seed(args.seed, var, epoch)).shuffle(order)
        total = 0.
        for ix in batches(len(order), args.train_batch_size, order):
            opt.zero_grad(set_to_none=True)
            current = dict(handles); current[var] = dict(handles[var], basis=align.basis())
            value, _ = batch_loss(model, banks['train'], ix, caches['train'][ix].to(args.device), current,
                                  var, weights, meta, args, pad, True)
            torch.nn.utils.clip_grad_norm_(align.parameters(), 1., error_if_nonfinite=True)
            opt.step(); total += value*len(ix)
        counts = {}
        with torch.no_grad():
            basis = align.basis().detach()
            current = dict(handles); current[var] = dict(handles[var], basis=basis)
            for ix in batches(len(banks['cal']), args.eval_batch_size):
                _, batch = batch_loss(model, banks['cal'], ix, caches['cal'][ix].to(args.device), current,
                                      var, weights, meta, args, pad, False)
                for k, n in batch.items(): counts[k] = counts.get(k, 0)+n
        metrics = {k: n/len(banks['cal']) for k,n in counts.items()}
        score = min(metrics.values()) if args.cal_selection == 'min' else metrics['direct_iia']
        record = dict(epoch=epoch, train_loss=total/len(order), cal_score=score, **metrics)
        history.append(record); print(f'[GDAS {var} L{layer}] {record}', flush=True)
        if score > best:
            best = score
            ck = dict(signature=signature, variable=var, layer=layer, basis=basis.cpu().clone(),
                      seed=args.seed, model=args.model, dim=args.dim, best_epoch=epoch,
                      cal_iia=metrics['direct_iia'], cal_score=score, cal_metrics=metrics)
        save_torch(progress, dict(signature=signature, epoch=epoch, alignment=align.state_dict(),
                                  optimizer=opt.state_dict(), best=best, history=history, best_checkpoint=ck))
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder/'history.csv', history); save_torch(path, ck)
    progress.unlink(missing_ok=True)
    return ck


def run(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dataset, root, dest = map(Path, (args.dataset, args.sdas_root, args.output))
    if dest.resolve() in {root.resolve(), dataset.resolve()} or (args.sdas_if_root and dest.resolve() == Path(args.sdas_if_root).resolve()):
        raise ValueError('Use a separate GDAS output directory')
    meta = json.loads((dataset/'metadata.json').read_text())
    settings = json.loads((root/'settings.json').read_text())
    if meta['schema'] != SCHEMA or settings['schema'] != 'relative_sdas_v4' or settings['dataset_sha256'] != sha(dataset/'metadata.json'):
        raise ValueError('SDAS / dataset mismatch')
    if any(meta[k] != settings[k] for k in ('model','dtype')):
        raise ValueError('Expected matching v4 SDAS settings')
    for k in ('model','dtype','dim','loss','seed'):
        setattr(args,k,settings[k])
    for k in ('epochs','lr','train_batch_size','eval_batch_size'):
        if getattr(args,k) is None: setattr(args,k,settings[k])
    config = json.loads(Path(args.config).read_text()) if args.config else DEFAULT_CONFIG.copy()
    if set(config) != set(VARS) or not all(type(l) is int and l >= 0 for l in config.values()) or not ordered(config):
        raise ValueError('Invalid config')
    if min(args.epochs,args.train_batch_size,args.eval_batch_size,args.batch_size,args.readout_epochs,args.readout_train_size,args.readout_cal_size,args.recipient_pool_size) < 1 or args.lr <= 0:
        raise ValueError('Training and evaluation counts and lr must be positive')
    tok = AutoTokenizer.from_pretrained(args.model,use_fast=True)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    pad = tok.pad_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=getattr(torch,args.dtype)).to(args.device).eval()
    model.requires_grad_(False)
    handles = {v: load_handle(root,v,config[v],settings,model,args.device) for v in VARS}
    sig = dict(version=1,dataset_sha256=settings['dataset_sha256'],seed=args.seed,readout_epochs=args.readout_epochs,
               readout_train_size=args.readout_train_size,readout_cal_size=args.readout_cal_size,batch_size=args.batch_size,
               device=args.device,recipient_pool_size=args.recipient_pool_size,no_recipient=False)
    run_sig = dict(sig,config=config,sdas_handles={v:h['sha256'] for v,h in handles.items()},
                   weights=args.weights,scope=args.scope,init=args.init,cal_selection=args.cal_selection,
                   epochs=args.epochs,lr=args.lr,train_batch_size=args.train_batch_size,eval_batch_size=args.eval_batch_size,loss=args.loss)
    dest.mkdir(parents=True,exist_ok=True)
    stamp=dest/'settings.json'
    if stamp.exists() and json.loads(stamp.read_text()) != run_sig: raise ValueError('Output settings changed; choose another folder')
    save_json(stamp,run_sig)
    pools = {s:factual_pool(dataset,meta,tok,s,n,stable_seed(args.seed,s,'if_pool')) for s,n in [('train',args.readout_train_size),('cal',args.readout_cal_size)]}
    def readout(v,h,baseline=False):
        rsig=dict(sig,variable=v,layer=h['layer'],checkpoint_sha256=h['sha256'])
        local=dest/'readouts'/f'{v}_L{h["layer"]}.pt'
        if baseline and args.sdas_if_root:
            old=Path(args.sdas_if_root)/'readouts'/local.name
            if old.exists():
                return fit_readout(model,v,h,pools,meta,args,pad,old,rsig)
        return fit_readout(model,v,h,pools,meta,args,pad,local,rsig)
    order = list(OBJECT_VARS) if args.scope=='objects' else ['AP','Q',*OBJECT_VARS]
    for v in VARS:
        if v not in order:
            handles[v]['readout']=readout(v,handles[v],True)
    for v in order:
        mode='controlled'
        banks={s:prepare(read_bank(dataset,meta,s,mode,v),tok,meta['layout'],meta['answer_ids']) for s in ('train','cal')}
        folder=dest/'trained_handles'/f'{v}_L{config[v]}'
        signature=dict(run_sig,variable=v,layer=config[v],deps={d:handles[d]['sha256'] for d in DESC[v]})
        ck=train_one(model,v,handles,banks,meta,args,pad,signature,folder)
        handles[v]={**ck,'basis':ck['basis'].float().to(args.device),'sha256':sha(folder/'das.pt')}
        handles[v]['readout']=readout(v,handles[v])
    # Same held-out banks, factual pools, recipient seed and metric implementation as SDAS IF.
    args.no_recipient=False
    pool=factual_pool(dataset,meta,tok,'test',args.recipient_pool_size,stable_seed(args.seed,'test','if_pool'))
    tag='_'.join(f'{v}L{config[v]}' for v in VARS); out=dest/tag; out.mkdir(exist_ok=True)
    eval_sig=dict(run_sig,handles={v:h['sha256'] for v,h in handles.items()})
    if (out/'settings.json').exists() and json.loads((out/'settings.json').read_text()) != eval_sig:
        print("[WARNING: IGNORED]", 'IF checkpoint signature changed', flush=True)
    save_json(out/'settings.json',eval_sig)
    results={}; all_rows=[]
    for v in VARS:
        results[v]={}
        for mode in MODES:
            if mode=='diagnostic' and v not in ('Q','AP'): continue
            folder=out/v/mode; folder.mkdir(parents=True,exist_ok=True)
            if (folder/'metrics.json').exists() and (folder/'predictions.csv').exists():
                metrics=json.loads((folder/'metrics.json').read_text())
            else:
                rows=read_bank(dataset,meta,'test',mode,v)
                metrics,preds=evaluate_bank(model,tok,meta,rows,v,mode,handles,pool,args,pad)
                write_csv(folder/'predictions.csv',preds); save_json(folder/'metrics.json',metrics)
            results[v][mode]=metrics
            for name,m in metrics.items(): all_rows.append(dict(config=tag,**config,intervention=v,dataset=mode,metric=name,**m))
            print(f'[IF GDAS] {v} {mode} IIA={metrics["direct_iia"]["value"]:.4f} joint={metrics["joint"]["value"]:.4f}',flush=True)
            write_csv(out/'metrics.csv',all_rows); save_json(out/'metrics.json',results); write_csv(dest/'summary.csv',all_rows)
    print('Results:',dest,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True); p.add_argument('--sdas-root',required=True)
    p.add_argument('--sdas-if-root'); p.add_argument('--output',required=True); p.add_argument('--config')
    p.add_argument('--device',default='cuda:0'); p.add_argument('--scope',choices=['all','objects'],default='all')
    p.add_argument('--weights',default='full',help='original/readout/full or AP-Q-O weights, farthest to nearest; legacy six digits also supported')
    p.add_argument('--init',choices=['random','sdas'],default='random')
    p.add_argument('--cal-selection',choices=['min','iia'],default='min')
    p.add_argument('--epochs',type=int); p.add_argument('--lr',type=float)
    p.add_argument('--train-batch-size',type=int); p.add_argument('--eval-batch-size',type=int)
    p.add_argument('--batch-size',type=int,default=16); p.add_argument('--readout-epochs',type=int,default=50)
    p.add_argument('--readout-train-size',type=int,default=1300); p.add_argument('--readout-cal-size',type=int,default=520)
    p.add_argument('--recipient-pool-size',type=int,default=1000)
    args=p.parse_args()
    try: args.weights = validate_weights(args.weights)
    except ValueError as exc: p.error(str(exc))
    run(args)

if __name__=='__main__': main()
