#!/usr/bin/env python3
"""Extend the original 84 configurations without changing any legacy artifacts.
One process per AT layer. New GDAS training: 800/200, 10 epochs; test: 200.
"""
import argparse
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import mcqa_grid_3objects as grid

D, S, I, G, C, P = grid.data, grid.sdas, grid.iff, grid.gdas, grid.caching, grid.plan
ROOT = Path('results_mcqa_3objects_grid_test200_seed0')
DATA = Path('data_mcqa_3objects_v4_full_balanced_seed0')
SDAS = Path('results_mcqa_3objects_v4_full_balanced_sdas_seed0')
IFROOT = Path('results_mcqa_3objects_v4_full_balanced_if_seed0')
EXT = ROOT / 'extension91_ep10'
ORIGINAL = 'GDAS_22-0022-000022'
VARS = P.VARS


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def read(path):
    return json.loads(path.read_text())


def stamp(path, value):
    if path.exists():
        require(read(path) == value, f'Signature mismatch: {path}')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        S.save_json(path, value)


def config(o, ap, at):
    return dict(O1_swap=o, O2_swap=o, O3_swap=o, Q=8, AP=ap, AT=at)


def configs(at):
    return [config(o, ap, at) for o, ap in itertools.product(range(5), range(10, 15))
            if o == 4 or ap in (10, 14)]


def preflight(at):
    old = read(ROOT / 'cache/settings.json')
    meta = read(DATA / 'metadata.json')
    settings = read(SDAS / 'settings.json')
    common = {k: old[k] for k in ('version','dataset_sha256','model','revision','dtype','seed','dim','code')}
    ds_hash = D.sha(DATA / 'metadata.json')
    require(ds_hash == settings['dataset_sha256'] == common['dataset_sha256'], 'Original dataset hash mismatch')
    require(meta['schema'] == D.SCHEMA and settings['schema'] == 'relative_sdas_v4', 'Wrong schema')
    require(common['seed'] == settings['seed'] == 0 and common['dim'] == settings['dim'] == 128, 'Wrong seed or dim')
    for k in ('model','dtype'):
        require(meta[k] == settings[k] == common[k], f'Mismatch: {k}')
    for k, v in dict(lr=.01, train_batch_size=8, eval_batch_size=16, loss='full_vocab', init='random', cal_selection='min', device='cuda:0').items():
        require(old['training'][k] == v, f'Unexpected legacy setting {k}')
    for k, v in dict(readout_epochs=50, readout_train_size=1300, readout_cal_size=520, batch_size=16, recipient_pool_size=1000, device='cuda:0', no_recipient=False).items():
        require(old['readout'][k] == v, f'Unexpected legacy readout setting {k}')
    require(old['revision'], 'Missing model revision')
    for v in VARS:
        for split,n in [('train',800),('cal',200)]:
            rows = D.read_bank(DATA,meta,split,'controlled',v)
            require(len(rows) == n if split == 'train' else len(rows) >= n, f'Wrong bank {split}/{v}: {len(rows)}')
        for mode in I.MODES:
            if mode == 'diagnostic' and v not in ('Q','AP'):
                continue
            require(len(D.read_bank(DATA,meta,'test',mode,v)) >= 200, f'Short test bank {mode}/{v}')
    required = configs(at)
    require(len(required) == 13, 'Bad extension grid')
    baseline = {}
    for v in VARS:
        for layer in sorted({c[v] for c in required}):
            p = SDAS / 'trained_handles' / f'{v}_L{layer}' / 'das.pt'
            require(p.is_file(), f'Missing SDAS checkpoint (will NOT retrain): {p}')
            ck = torch.load(p, map_location='cpu', weights_only=True)
            if ck['signature'] != dict(settings, variable=v, layer=layer): print(f'[WARNING: IGNORED] SDAS signature mismatch: {p}', flush=True)
            baseline[v,layer] = D.sha(p)
    # Validate all 84 original result markers; don't alter their directories.
    for method in ('SDAS',ORIGINAL):
        for o,ap,a in itertools.product(range(4),range(11,14),range(24,31)):
            folder = ROOT / method / P.tag_for(config(o,ap,a))
            require(C.complete(folder), f'Missing/invalid old result: {folder}')
            m = read(folder/'settings.json')
            require(m['config'] == config(o,ap,a) and m['method'] == method, f'Invalid old manifest: {folder}')
            require(m['dataset_sha256'] == ds_hash and m['revision'] == common['revision'], f'Wrong original dataset/model: {folder}')
    print(f'[CHECK] AT={at}: 13 new configs/method; original epochs={old["training"]["epochs"]}; missing GDAS=10 epochs; cal/test=200', flush=True)
    return old,common,meta,settings,required


class ExtensionCache(C.HandleCache):
    def __init__(self,*args,old,**kwargs):
        super().__init__(*args,**kwargs)
        self.old = old
        self.old_cache = ROOT/'cache'
        self.stats.update(legacy_train_hit=0,legacy_readout_hit=0,legacy_eval_hit=0)

    def get_trained(self,v,h,handles,method):
        weights = P.effective_deps(v,method)
        deps = {}
        for d,(wm,wr) in weights.items():
            deps[d] = {'basis_checkpoint': handles[d]['sha256']}
            if wr:
                deps[d]['readout'] = handles[d]['readout_sha256']
        extra = dict(variable=v,layer=h['layer'],active_weights={d:list(w) for d,w in weights.items()},deps=deps,
                     initial_checkpoint=h['sha256'] if self.args.init == 'sdas' else None)
        legacy_sig = dict(self.old['training'], **extra)
        oldpath = self.old_cache/'trained_handles'/f'{v}_L{h["layer"]}'/P.key(legacy_sig)/'das.pt'
        if oldpath.is_file():
            ck = torch.load(oldpath,map_location='cpu',weights_only=True)
            require(ck['signature'] == legacy_sig, f'Old checkpoint signature mismatch: {oldpath}')
            self.stats['legacy_train_hit'] += 1
            print('[REUSE OLD GDAS]',v,h['layer'],oldpath,flush=True)
            return dict(ck,basis=ck['basis'].float().to(self.args.device),sha256=D.sha(oldpath),path=str(oldpath))
        sig = dict(self.train_sig,**extra)
        folder = self.cache/'trained_handles'/f'{v}_L{h["layer"]}'/P.key(sig)
        # Upstream training code only warns on mismatches; enforce strict validation here.
        for name in ('das.pt','progress.pt'):
            p = folder/name
            if p.exists():
                ck = torch.load(p,map_location='cpu',weights_only=True)
                require(ck['signature'] == sig, f'Extension checkpoint mismatch: {p}')
        if v not in self.banks:
            self.banks[v] = {}
            for split,n in [('train',800),('cal',200)]:
                rows = D.read_bank(self.dataset,self.meta,split,'controlled',v)
                require(len(rows)>=n,f'Short {split} bank for {v}')
                self.banks[v][split] = S.prepare(rows[:n],self.tok,self.meta['layout'],self.meta['answer_ids'])
        return super().get_trained(v,h,handles,method)

    def attach_readout(self,v,h,is_sdas=False):
        sig = dict(self.rsig0,variable=v,layer=h['layer'],checkpoint_sha256=h['sha256'])
        rid = P.key(dict(self.common,readout=sig))
        candidates = [self.old_cache/'readouts'/rid/'readout.pt']
        if is_sdas:
            candidates.append(IFROOT/'readouts'/f'{v}_L{h["layer"]}.pt')
        for path in candidates:
            if not path.is_file():
                continue
            ro = torch.load(path,map_location='cpu',weights_only=True)
            if ro['signature'] != sig:
                if path == candidates[0]:
                    raise RuntimeError(f'Old readout signature mismatch: {path}')
                continue
            h['readout'] = {**ro,'W':ro['W'].to(self.args.device),'b':ro['b'].to(self.args.device)}
            h['readout_sha256'] = D.sha(path)
            h['readout_path'] = str(path)
            self.stats['legacy_readout_hit'] += 1
            print('[REUSE OLD READOUT]',v,h['layer'],flush=True)
            return h
        path = self.cache/'readouts'/rid/'readout.pt'
        if path.exists():
            ro = torch.load(path,map_location='cpu',weights_only=True)
            require(ro['signature']==sig,f'Extension readout mismatch: {path}')
        return super().attach_readout(v,h,is_sdas)

    def evaluate(self,v,mode,handles,target):
        hs = {d:[handles[d]['sha256'],handles[d]['readout_sha256']] for d in (v,*I.DESC[v])}
        sig = dict(self.common,readout=self.rsig0,intervention=v,mode=mode,handles=hs,evaluation=C.evaluation_identity())
        folder = self.old_cache/'eval'/P.key(sig)
        path = folder/'metrics.json'
        if path.is_file() and (folder/'settings.json').is_file() and read(folder/'settings.json') == sig:
            metrics = read(path)
            if metrics.get('direct_iia',{}).get('n') == 200 and I.joint_metrics_complete(metrics,v):
                self.stats['legacy_eval_hit'] += 1
                C.copy_result(path,target/'metrics.json')
                return metrics
        # Older evaluator schemas are not treated as equivalent; recompute only if needed.
        return super().evaluate(v,mode,handles,target)


def run(at, check):
    old,common,meta,settings,requested = preflight(at)
    if check:
        return
    dest = EXT/f'at{at}'
    # Store real new code identity separately, preserving the legacy lookup identity.
    code = {m.__name__:D.sha(Path(m.__file__)) for m in (D,S,I,G,P,C)}
    code['grid'] = D.sha(Path(grid.__file__))
    code['extension'] = D.sha(Path(__file__))
    new_train = dict(old['training'],epochs=10,n_train=800,n_cal=200,bank_policy='original_first_n',extension_code=code)
    new_settings = dict(legacy_common=common,training=new_train,readout=old['readout'],n_test=200,evaluation=C.evaluation_identity())
    stamp(dest/'settings.json',new_settings)
    args = SimpleNamespace(**{k:old['training'][k] for k in ('seed','model','dtype','dim','lr','train_batch_size','eval_batch_size','loss','init','cal_selection','device')},
                           **{k:old['readout'][k] for k in ('readout_epochs','readout_train_size','readout_cal_size','batch_size','recipient_pool_size','no_recipient')},
                           epochs=10,sdas_if_root=str(IFROOT))
    tok = AutoTokenizer.from_pretrained(args.model,revision=common['revision'],use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model,revision=common['revision'],torch_dtype=getattr(torch,args.dtype)).to(args.device).eval()
    require(model.config._commit_hash == common['revision'],'Wrong model revision')
    model.requires_grad_(False)
    cache = ExtensionCache(SDAS,DATA,dest/'cache',settings,model,tok,meta,args,tok.pad_token_id,common,old['readout'],new_train,old=old)
    for method in ('SDAS','original'):
        method_dir = dest/grid.method_name(method)
        method_dir.mkdir(parents=True,exist_ok=True)
        for c in requested:
            tag = P.tag_for(c)
            out = method_dir/tag
            if C.complete(out):
                print('[RESUME CONFIG]',method,tag,flush=True)
                continue
            handles = {v:cache.get_sdas(v,c[v]) for v in VARS}
            if method == 'SDAS':
                for v in VARS:
                    cache.attach_readout(v,handles[v],True)
            else:
                cache.attach_readout('AT',handles['AT'],True)
                for v in ('AP','Q',*P.OBJECT_VARS):
                    handles[v] = cache.get_trained(v,handles[v],handles,method)
                    cache.attach_readout(v,handles[v])
            manifest = {v:dict(layer=c[v],checkpoint=h['path'],checkpoint_sha256=h['sha256'],readout=h['readout_path'],readout_sha256=h['readout_sha256'],checkpoint_training=h['signature']) for v,h in handles.items()}
            stamp(out/'settings.json',dict(new_settings,config=c,method=grid.method_name(method),handles=manifest))
            rows,results = [],{}
            for v in VARS:
                results[v] = {}
                for mode in I.MODES:
                    if mode == 'diagnostic' and v not in ('Q','AP'):
                        continue
                    metrics = cache.evaluate(v,mode,handles,out/v/mode)
                    require(metrics['direct_iia']['n']==200,f'Wrong test size: {tag}/{v}/{mode}')
                    results[v][mode] = metrics
                    for name,m in metrics.items():
                        rows.append(dict(config=tag,**c,intervention=v,dataset=mode,metric=name,**m))
            S.write_csv(out/'metrics.csv',rows)
            S.save_json(out/'metrics.json',results)
            S.save_json(out/'complete.json',C.completion_stamp(out))
            S.save_json(dest/'cache_stats.json',cache.stats)
            print('[DONE]',method,tag,cache.stats,flush=True)
        C.rebuild_summary(method_dir)
    print('[FINISHED]',at,cache.stats,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--at',type=int,choices=range(24,31),required=True)
    p.add_argument('--check',action='store_true')
    a = p.parse_args()
    run(a.at,a.check)
