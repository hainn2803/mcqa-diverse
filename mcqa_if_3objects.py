#!/usr/bin/env python3
"""Evaluate frozen v4 SDAS handles: readouts, replay, restoration, recipient tests.
No DAS retraining. All IF targets use the base SCM with surgical interventions.
"""
import argparse
import csv
import hashlib
import itertools
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from mcqa_dataset_3objects import (VARS, OBJECT_VARS, OBJECTS, LETTERS, SCHEMA,
    read_bank, token_positions, answer_ids, values, final_logits, render, sha)
from mcqa_sdas_3objects import batches, stable_seed, hidden, project, save_json, write_csv

DESC = {v: ('Q','AP','AT') for v in OBJECT_VARS}
DESC.update(Q=('AP','AT'), AP=('AT',), AT=())
MODES = ('controlled', 'sensitive', 'invariance')
JOINT_EVAL_VERSION = 2


def joint_metric_name(chain, mediator, kind):
    suffix = f'via_{mediator}_replay' if kind == 'replay' else f'restored_via_{mediator}'
    return 'Joint_' + '_'.join((*chain, 'Y')) + '_' + suffix


def component_metric_name(v, mediator, kind):
    return f'{v}_via_{mediator}_replay' if kind == 'replay' else f'{v}_restored_via_{mediator}'


def joint_metrics_complete(metrics, var):
    desc = DESC[var]
    for i, d in enumerate(desc):
        chain = desc[i:]
        for kind in ('replay', 'restored'):
            if joint_metric_name(chain, d, kind) not in metrics:
                return False
            if any(component_metric_name(v, d, kind) not in metrics for v in chain):
                return False
    return True


def keys(var, pair=None):
    if var in OBJECT_VARS:
        return pair['intervention'] if pair is not None else [f'O{i}' for i in range(1,4)]
    if var == 'AP':
        return [f'AP{i}' for i in range(4)]
    return [var]


def encode(tok, scene, meta):
    x = token_positions(tok, scene)
    if x['layout'] != meta['layout'] or answer_ids(tok,x) != meta['answer_ids']:
        raise ValueError('Tokenizer layout or answer IDs differ from dataset')
    return x


@torch.no_grad()
def forward(model, examples, handles, capture, patches, device, pad, pair_rows=None):
    """patches[var] = donor activation tensor. Capture after patches at block output."""
    active = set(capture) | set(patches)
    positions = {}
    for v in active:
        rows = []
        for i, ex in enumerate(examples):
            p = pair_rows[i] if pair_rows is not None else None
            rows.append([ex['positions'][k] for k in keys(v,p)])
        positions[v] = torch.tensor(rows, device=device)
    row = torch.arange(len(examples), device=device)[:,None]
    states = {}; hooks = []
    def make_hook(layer):
        def hook(module, inp, out):
            h = hidden(out)
            for v in VARS:
                if v not in patches or handles[v]['layer'] != layer:
                    continue
                pos = positions[v]
                updated = h.clone()
                updated[row,pos] = project(h[row,pos], patches[v].to(device), handles[v]['basis'], v)
                h = updated
            for v in capture:
                if handles[v]['layer'] == layer:
                    states[v] = h[row,positions[v]].detach()
            return (h,*out[1:]) if isinstance(out,tuple) else h
        return hook
    try:
        for layer in sorted({handles[v]['layer'] for v in active}):
            hooks.append(model.model.layers[layer].register_forward_hook(make_hook(layer)))
        logits = final_logits(model, examples, pad, device)
    finally:
        for hook in hooks:
            hook.remove()
    return logits, states


def classes(var, layout):
    if var in OBJECT_VARS: return list(OBJECTS)
    if var == 'Q': return list(layout)
    if var == 'AP': return list(range(4))
    return list(LETTERS)


def projected(states, h, var):
    x = states.float()
    if var == 'AP': x = x.flatten(1)
    elif var in OBJECT_VARS: x = x.reshape(-1,x.shape[-1])
    else: x = x[:,0]
    return x @ h['basis']


def label_tensor(rows, var, field, layout, device, pair_rows=None):
    cls = classes(var,layout)
    labels = []
    for i,p in enumerate(rows):
        if var in OBJECT_VARS:
            labels.extend(cls.index(p[field][k]) for k in keys(var, None if pair_rows is None else pair_rows[i]))
        else:
            labels.append(cls.index(p[field][var]))
    return torch.tensor(labels,device=device)


def factual_pool(dataset,meta,tok,split,n,seed):
    seen={}
    for v in VARS:
        for p in read_bank(dataset,meta,split,'controlled',v):
            for side in ('base','source'):
                s=p[side]; prompt=render(s)[0]
                if prompt not in seen: seen[prompt]=s
    scenes=list(seen.values()); random.Random(seed).shuffle(scenes)
    scenes=scenes[:n]
    if not scenes: raise ValueError('Empty factual pool')
    return [(s,encode(tok,s,meta),values(s,meta['layout'])) for s in scenes]


@torch.no_grad()
def collect_readout(model, pool, var, h, meta, args, pad):
    xs=[]; ys=[]
    for ix in batches(len(pool),args.batch_size):
        batch=[pool[i] for i in ix]
        _, states=forward(model,[x[1] for x in batch],{var:h},[var],{},args.device,pad)
        xs.append(projected(states[var],h,var).cpu())
        rows=[{'v':x[2]} for x in batch]
        ys.append(label_tensor(rows,var,'v',meta['layout'],'cpu'))
    return torch.cat(xs).to(args.device),torch.cat(ys).to(args.device)


def fit_readout(model,var,h,pools,meta,args,pad,path,signature):
    if path.exists():
        ro=torch.load(path,map_location='cpu',weights_only=True)
        if ro['signature'] != signature: print("[WARNING: IGNORED]", f'Readout signature differs: {path}', flush=True)
        return {**ro,'W':ro['W'].to(args.device),'b':ro['b'].to(args.device)}
    torch.manual_seed(stable_seed(args.seed,var,h['layer'],'if_readout'))
    x,y=collect_readout(model,pools['train'],var,h,meta,args,pad)
    xv,yv=collect_readout(model,pools['cal'],var,h,meta,args,pad)
    n_classes=len(classes(var,meta['layout']))
    if len(y.unique()) != n_classes or len(yv.unique()) != n_classes:
        raise ValueError(f'Missing readout classes for {var}; increase factual pool sizes')
    mean=x.mean(0); scale=x.std(0,unbiased=False).clamp_min(1e-4)
    x=(x-mean)/scale; xv=(xv-mean)/scale
    head=nn.Linear(x.shape[-1],n_classes).to(args.device)
    opt=torch.optim.AdamW(head.parameters(),lr=.01,weight_decay=.01)
    best=-1
    for ep in range(args.readout_epochs):
        for ix in torch.randperm(len(y),device=args.device).split(256):
            opt.zero_grad(); F.cross_entropy(head(x[ix]),y[ix]).backward(); opt.step()
        with torch.no_grad():
            acc=(head(xv).argmax(-1)==yv).float().mean().item()
            if acc>best:
                best=acc; W=(head.weight/scale).detach().clone(); b=(head.bias-W@mean).detach().clone(); epoch=ep+1
    ro=dict(signature=signature,W=W.cpu(),b=b.cpu(),cal_acc=best,best_epoch=epoch,
            classes=classes(var,meta['layout']),n_train=len(y),n_cal=len(yv))
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp'); torch.save(ro,tmp); tmp.replace(path)
    print(f'[READOUT] {var} L{h["layer"]} cal={best:.4f}',flush=True)
    return {**ro,'W':W,'b':b}


def readout_ok(states,h,var,rows,field,layout,device):
    pred=(projected(states,h,var)@h['readout']['W'].T+h['readout']['b']).argmax(-1)
    expected=label_tensor(rows,var,field,layout,device,rows)
    ok=pred==expected
    return ok.reshape(len(rows),-1).all(-1),ok.reshape(len(rows),-1)


class Counts:
    def __init__(self): self.data={}
    def add(self,name,ok,mask=None):
        if mask is not None: ok=ok[mask]
        a=self.data.setdefault(name,[0,0]); a[0]+=int(ok.sum()); a[1]+=ok.numel()
    def result(self):
        return {k:dict(value=a[0]/a[1] if a[1] else None,n=a[1],correct=a[0]) for k,a in self.data.items()}


def y_ok(logits, ys, ids):
    expected=torch.tensor([LETTERS.index(y) for y in ys],device=logits.device)
    return logits[:,ids].argmax(-1)==expected


def choose_recipient(pool,p,d,same,rng):
    # A fresh factual recipient; exclude both prompts from the original pair.
    # Same/different refers to recipient D vs expected generated D, not Y.
    excluded=(p['base'],p['source'])
    target=p['targets'][d]
    for idx in rng.sample(range(len(pool)),len(pool)):
        rec=pool[idx]
        if rec[0] not in excluded and (rec[2][d]==target)==same:
            return rec
    raise ValueError(f'No suitable recipient: {d}, same={same}')


@torch.no_grad()
def evaluate_bank(model,tok,meta,rows,var,mode,handles,recipient_pool,args,pad):
    counts=Counts(); ids=meta['answer_ids']; layout=meta['layout']; device=args.device
    desc=DESC[var]; cap=(var,*desc)
    rng=random.Random(stable_seed(args.seed,var,mode,'recipients'))
    encoded=[(encode(tok,p['base'],meta),encode(tok,p['source'],meta)) for p in rows]
    for ix in batches(len(rows),args.batch_size):
        batch=[rows[i] for i in ix]; b=[encoded[i][0] for i in ix]; s=[encoded[i][1] for i in ix]
        by=[p['base_values']['Y'] for p in batch]; sy=[p['source_values']['Y'] for p in batch]; cy=[p['targets']['Y'] for p in batch]
        changed=torch.tensor([a!=c for a,c in zip(by,cy)],device=device)
        def add(name,ok,subsets=True):
            counts.add(name,ok)
            if subsets:
                counts.add(name+'__cf_changed',ok,changed)
                counts.add(name+'__cf_unchanged',ok,~changed)
        lb,clean=forward(model,b,handles,cap,{},device,pad,batch)
        ls,src=forward(model,s,handles,cap,{},device,pad,batch)
        ly,generated=forward(model,b,handles,cap,{var:src[var]},device,pad,batch)
        direct=y_ok(ly,cy,ids); add('Y_after_'+var,direct); add('direct_iia',direct)
        add('clean_base_acc',y_ok(lb,by,ids),False); add('clean_source_acc',y_ok(ls,sy,ids),False)
        add('Y_raw_after_'+var,ly.argmax(-1)==torch.tensor([ids[LETTERS.index(y)] for y in cy],device=device))
        joint=direct.clone(); med_ok={}
        for d in cap:
            for side,states,field in [('clean_base',clean,'base_values'),('clean_source',src,'source_values'),('after_'+var,generated,'targets')]:
                ok,per_token=readout_ok(states[d],handles[d],d,batch,field,layout,device)
                name=f'{d}_{side}'; add(name,ok,side.startswith('after'))
                if d in OBJECT_VARS:
                    add(name+'_anchor',per_token[:,0],side.startswith('after'))
                    if per_token.shape[1]==2: add(name+'_partner',per_token[:,1],side.startswith('after'))
                if side.startswith('after'):
                    joint &= ok; med_ok[d]=ok
        for i, d in enumerate(desc):
            chain = desc[i:]
            # Same two forward passes as before; capture the full downstream chain.
            replay,replay_states=forward(model,b,handles,chain,{d:generated[d]},device,pad,batch)
            restore,restore_states=forward(model,b,handles,chain,{var:src[var],d:clean[d]},device,pad,batch)
            # In this SCM restoring d blocks the upstream path; the downstream target is base.
            for p in batch:
                overrides = {v: p['source_values'][v] for v in p['intervention']}
                overrides[d] = p['base_values'][d]
                restored = values(p['base'], layout, overrides)
                if any(restored[v] != p['base_values'][v] for v in (*chain, 'Y')):
                    raise ValueError(f'Non-base restoration target for {var} via {d}')
            replay_ok=y_ok(replay,cy,ids); restore_ok=y_ok(restore,by,ids)
            add(f'Y_via_{d}_replay',replay_ok)
            add(f'Y_restored_via_{d}',restore_ok)
            # Full downstream correctness is measured in the actual replay/restore pass.
            for kind, states, y_correct, field in (
                ('replay', replay_states, replay_ok, 'targets'),
                ('restored', restore_states, restore_ok, 'base_values'),
            ):
                downstream_joint = y_correct.clone()
                for v in chain:
                    ok, _ = readout_ok(states[v], handles[v], v, batch, field, layout, device)
                    add(component_metric_name(v, d, kind), ok)
                    downstream_joint &= ok
                add(joint_metric_name(chain, d, kind), downstream_joint)
            # Keep legacy direct-pass diagnostics separate from same-pass joint metrics.
            add(f'Joint_{d}_Y_after_{var}',med_ok[d]&direct)
            legacy_suffix = '__legacy_direct' if len(chain) == 1 else ''
            add(f'Joint_{d}_Y_via_{d}_replay'+legacy_suffix,med_ok[d]&replay_ok)
            add(f'Joint_{d}_Y_restored_via_{d}'+legacy_suffix,med_ok[d]&direct&restore_ok)
            d_changed=torch.tensor([p['targets'][d]!=p['base_values'][d] for p in batch],device=device)
            counts.add('Y_restored_via_'+d+'__mediator_changed',restore_ok,d_changed)
            counts.add('Y_restored_via_'+d+'__direct_correct',restore_ok,direct)
            if not args.no_recipient:
                for same in (False,True):
                    recipients=[choose_recipient(recipient_pool,p,d,same,rng) for p in batch]
                    rx=[r[1] for r in recipients]
                    expected=[values(r[0],layout,{d:p['targets'][d]})['Y'] for r,p in zip(recipients,batch)]
                    rlog,_=forward(model,rx,handles,(),{d:generated[d]},device,pad)
                    rok=y_ok(rlog,expected,ids); suffix='same' if same else 'different'
                    name=f'Y_after_{d}_replay_recipient_{suffix}'; add(name,rok)
                    add(f'Joint_{d}_Y_after_{d}_replay_recipient_{suffix}',med_ok[d]&rok)
        joint_name='Joint_'+'_'.join((*cap,'Y'))+'_after_'+var
        add(joint_name,joint); add('joint',joint)
    result=counts.result()
    assert result['joint']['correct']<=result['direct_iia']['correct']
    for d in cap:
        assert result['joint']['correct']<=result[f'{d}_after_{var}']['correct']
    for i, d in enumerate(desc):
        chain = desc[i:]
        for kind in ('replay', 'restored'):
            joint_score = result[joint_metric_name(chain, d, kind)]
            y_name = f'Y_via_{d}_replay' if kind == 'replay' else f'Y_restored_via_{d}'
            names = [y_name] + [component_metric_name(v, d, kind) for v in chain]
            for name in names:
                score = result[name]
                assert joint_score['n'] == score['n'] == len(rows), name
                assert joint_score['correct'] <= score['correct'], name
    return result,[]


def ordered(config):
    return max(config[v] for v in OBJECT_VARS)<config['Q']<config['AP']<config['AT']


def select_configs(root,args):
    if args.config:
        obj=json.loads(Path(args.config).read_text()); configs=obj if isinstance(obj,list) else [obj]
        for c in configs:
            if set(c)!=set(VARS) or not all(type(x)==int and x>=0 for x in c.values()) or not ordered(c):
                raise ValueError(f'Invalid ordered config: {c}')
        if len(configs)>args.max_configs: raise ValueError('Too many explicit configs')
        return configs
    promising=json.loads((root/'promising_layers.json').read_text())
    scores={}
    with (root/'summary.csv').open() as f:
        for r in csv.DictReader(f): scores[r['variable'],int(r['layer'])]=float(r['cal_iia'])
    if set(promising)!=set(VARS): raise ValueError('Complete SDAS sweep for all six targets first')
    layers={v:promising[v]['layers'] for v in VARS}
    if args.all_promising:
        out=[]
        for q,ap,at in itertools.product(layers['Q'],layers['AP'],layers['AT']):
            if not q<ap<at: continue
            for os in itertools.product(*[[l for l in layers[v] if l<q] for v in OBJECT_VARS]):
                out.append(dict(zip(VARS,(*os,q,ap,at))))
                if len(out)>args.max_configs: raise ValueError('Too many configs; use explicit --config or increase --max-configs')
    else:
        # Best sum of controlled calibration IIA among ordered promising configs.
        out=[]
        for q,ap,at in itertools.product(layers['Q'],layers['AP'],layers['AT']):
            if not q<ap<at: continue
            os=[[l for l in layers[v] if l<q] for v in OBJECT_VARS]
            if any(not x for x in os): continue
            best=[max(ls,key=lambda l:(scores[v,l],-l)) for v,ls in zip(OBJECT_VARS,os)]
            out.append(dict(zip(VARS,(*best,q,ap,at))))
        if out: out=[max(out,key=lambda c:(sum(scores[v,c[v]] for v in VARS),tuple(-c[v] for v in VARS)))]
    if not out: raise ValueError('No strictly ordered promising configuration; specify --config with completed layers')
    return out


def load_handle(root,var,layer,settings,model,device):
    path=root/'trained_handles'/f'{var}_L{layer}'/'das.pt'
    h=torch.load(path,map_location='cpu',weights_only=True)
    if h['signature'] != dict(settings,variable=var,layer=layer): print("[WARNING: IGNORED]", f'Checkpoint signature mismatch: {path}', flush=True)
    shape=(model.config.hidden_size*(4 if var=='AP' else 1),settings['dim'])
    if tuple(h['basis'].shape)!=shape: raise ValueError(f'Bad basis shape: {path}')
    return {**h,'basis':h['basis'].float().to(device),'sha256':sha(path)}


def run(args):
    from transformers import AutoTokenizer,AutoModelForCausalLM
    root=Path(args.sdas_root); dataset=Path(args.dataset); dest=Path(args.output)
    meta=json.loads((dataset/'metadata.json').read_text()); settings=json.loads((root/'settings.json').read_text())
    if meta['schema']!=SCHEMA or settings['schema']!='relative_sdas_v4' or settings['dataset_sha256']!=sha(dataset/'metadata.json'):
        print("[WARNING: IGNORED]", 'Dataset / SDAS signature mismatch', flush=True)
    if settings['model']!=meta['model'] or settings['dtype']!=meta['dtype']: raise ValueError('Model mismatch')
    configs=select_configs(root,args); print('[CONFIGS]',configs,flush=True)
    tok=AutoTokenizer.from_pretrained(meta['model'],use_fast=True)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    pad=tok.pad_token_id
    model=AutoModelForCausalLM.from_pretrained(meta['model'],torch_dtype=getattr(torch,meta['dtype'])).to(args.device).eval()
    model.requires_grad_(False)
    pools={split:factual_pool(dataset,meta,tok,split,n,stable_seed(args.seed,split,'if_pool')) for split,n in [('train',args.readout_train_size),('cal',args.readout_cal_size)]}
    pool=[] if args.no_recipient else factual_pool(dataset,meta,tok,'test',args.recipient_pool_size,stable_seed(args.seed,'test','if_pool'))
    sig=dict(version=1,dataset_sha256=settings['dataset_sha256'],seed=args.seed,readout_epochs=args.readout_epochs,
             readout_train_size=args.readout_train_size,readout_cal_size=args.readout_cal_size,batch_size=args.batch_size,
             device=args.device,recipient_pool_size=args.recipient_pool_size,no_recipient=args.no_recipient)
    dest.mkdir(parents=True,exist_ok=True)
    all_rows=[]
    for config in configs:
        tag='_'.join(f'{v}L{config[v]}' for v in VARS); folder=dest/tag; folder.mkdir(parents=True,exist_ok=True)
        handles={v:load_handle(root,v,config[v],settings,model,args.device) for v in VARS}
        run_sig=dict(sig,config=config,handles={v:h['sha256'] for v,h in handles.items()})
        stamp=folder/'settings.json'
        if stamp.exists() and json.loads(stamp.read_text())!=run_sig: raise ValueError(f'IF settings changed: {folder}')
        save_json(stamp,run_sig)
        for v,h in handles.items():
            ro_sig=dict(sig,variable=v,layer=h['layer'],checkpoint_sha256=h['sha256'])
            h['readout']=fit_readout(model,v,h,pools,meta,args,pad,dest/'readouts'/f'{v}_L{config[v]}.pt',ro_sig)
        config_rows=[]; results={}
        for v in VARS:
            results[v]={}
            for mode in args.modes:
                if mode=='diagnostic' and v not in ('Q','AP'): continue
                f=folder/v/mode; f.mkdir(parents=True,exist_ok=True)
                metrics = json.loads((f/'metrics.json').read_text()) if (f/'metrics.json').exists() else None
                if metrics is None or not joint_metrics_complete(metrics, v):
                    rows=read_bank(dataset,meta,'test',mode,v)
                    metrics,preds=evaluate_bank(model,tok,meta,rows,v,mode,handles,pool,args,pad)
                    save_json(f/'metrics.json',metrics)
                results[v][mode]=metrics
                for name,m in metrics.items():
                    config_rows.append(dict(config=tag,**config,intervention=v,dataset=mode,metric=name,**m))
                print(f'[IF] {v} {mode} IIA={metrics["direct_iia"]["value"]:.4f} joint={metrics["joint"]["value"]:.4f}',flush=True)
                write_csv(folder/'metrics.csv',config_rows); save_json(folder/'metrics.json',results)
        all_rows.extend(config_rows); write_csv(dest/'summary.csv',all_rows)
    print('IF results:',dest,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True); p.add_argument('--sdas-root',required=True)
    p.add_argument('--output',default='results_mcqa_3objects_if_seed0'); p.add_argument('--device',default='cuda:0')
    p.add_argument('--config',help='JSON dict or list of dicts with six variables and layer IDs')
    p.add_argument('--all-promising',action='store_true'); p.add_argument('--max-configs',type=int,default=100)
    p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES))
    p.add_argument('--batch-size',type=int,default=16); p.add_argument('--seed',type=int,default=0)
    p.add_argument('--readout-epochs',type=int,default=50); p.add_argument('--readout-train-size',type=int,default=1300)
    p.add_argument('--readout-cal-size',type=int,default=520); p.add_argument('--recipient-pool-size',type=int,default=1000)
    p.add_argument('--no-recipient',action='store_true')
    args=p.parse_args()
    if min(args.batch_size,args.readout_epochs,args.readout_train_size,args.readout_cal_size,args.recipient_pool_size,args.max_configs)<1:
        p.error('Counts must be positive')
    if args.config and args.all_promising: p.error('Choose --config or --all-promising')
    run(args)

if __name__=='__main__': main()
