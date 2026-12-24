"""Shared handle, readout, and IF cache for the three-object grid."""
import csv
import json
import os
import shutil
from pathlib import Path

import torch
import mcqa_dataset_3objects as data
import mcqa_sdas_3objects as sdas
import mcqa_if_3objects as iff
import mcqa_gdas_3objects as gdas
from mcqa_plan_3objects import key, effective_deps


def checked_stamp(path, sig):
    if path.exists() and json.loads(path.read_text()) != sig:
        print("[WARNING: IGNORED]", f'Signature mismatch: {path}', flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    sdas.save_json(path,sig)


def copy_result(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_suffix(dst.suffix+'.tmp')
    tmp.unlink(missing_ok=True)
    try:
        os.link(src,tmp)
    except OSError:
        shutil.copy2(src,tmp)
    tmp.replace(dst)


def evaluation_identity():
    return dict(version=iff.JOINT_EVAL_VERSION,
                evaluator_sha256=data.sha(Path(iff.__file__)),
                cache_sha256=data.sha(Path(__file__)))


def completion_stamp(folder):
    return dict(evaluation=evaluation_identity(),
                **{n:data.sha(folder/n) for n in ('metrics.csv','metrics.json')})


def complete(folder):
    names = ('metrics.csv','metrics.json')
    if not (folder/'complete.json').exists() or not all((folder/n).exists() for n in names):
        return False
    stamp = json.loads((folder/'complete.json').read_text())
    return all(stamp.get(n) == data.sha(folder/n) for n in names)


def rebuild_summary(method_dir):
    rows=[]
    for old in sorted(method_dir.glob('*/metrics.csv')):
        if not complete(old.parent):
            continue
        with old.open() as f:
            rows.extend(csv.DictReader(f))
    sdas.write_csv(method_dir/'summary.csv',rows)


class HandleCache:
    def __init__(self,root,dataset,cache,settings,model,tok,meta,args,pad,common,rsig0,train_sig):
        self.root=root
        self.dataset=dataset
        self.cache=cache
        self.settings=settings
        self.model=model
        self.tok=tok
        self.meta=meta
        self.args=args
        self.pad=pad
        self.common=common
        self.rsig0=rsig0
        self.train_sig=train_sig
        self.pools={s:iff.factual_pool(dataset,meta,tok,s,n,sdas.stable_seed(args.seed,s,'if_pool'))
                    for s,n in [('train',args.readout_train_size),('cal',args.readout_cal_size)]}
        self.recipients=iff.factual_pool(dataset,meta,tok,'test',args.recipient_pool_size,sdas.stable_seed(args.seed,'test','if_pool'))
        self.banks={}
        self.baseline={}
        self.readouts={}
        self.stats=dict(train=0,train_hit=0,readout=0,readout_hit=0,eval=0,eval_hit=0)

    def get_sdas(self,v,l):
        if (v,l) not in self.baseline:
            self.baseline[v,l]=iff.load_handle(self.root,v,l,self.settings,self.model,'cpu')
        h=dict(self.baseline[v,l])
        h['basis']=h['basis'].to(self.args.device)
        h['path']=str(self.root/'trained_handles'/f'{v}_L{l}'/'das.pt')
        return h

    def attach_readout(self,v,h,is_sdas=False):
        args=self.args
        sig=dict(self.rsig0,variable=v,layer=h['layer'],checkpoint_sha256=h['sha256'])
        rid=key(dict(self.common,readout=sig))
        path=self.cache/'readouts'/rid/'readout.pt'
        if not path.exists() and is_sdas and args.sdas_if_root:
            old=Path(args.sdas_if_root)/'readouts'/f'{v}_L{h["layer"]}.pt'
            if old.exists():
                ro=torch.load(old,map_location='cpu',weights_only=True)
                if ro['signature']==sig:
                    copy_result(old,path)
        if rid not in self.readouts:
            self.stats['readout_hit' if path.exists() else 'readout']+=1
            ro=iff.fit_readout(self.model,v,h,self.pools,self.meta,args,self.pad,path,sig)
            self.readouts[rid]={**ro,'W':ro['W'].cpu(),'b':ro['b'].cpu()}
        ro=self.readouts[rid]
        h['readout']={**ro,'W':ro['W'].to(args.device),'b':ro['b'].to(args.device)}
        h['readout_sha256']=data.sha(path)
        h['readout_path']=str(path)
        return h

    def get_trained(self,v,h,handles,method):
        args=self.args
        weights=effective_deps(v,method)
        deps={}
        for d,(wm,wr) in weights.items():
            deps[d]={'basis_checkpoint':handles[d]['sha256']}
            if wr:
                deps[d]['readout']=handles[d]['readout_sha256']
        sig=dict(self.train_sig,variable=v,layer=h['layer'],active_weights={d:list(w) for d,w in weights.items()},
                 deps=deps,initial_checkpoint=h['sha256'] if args.init=='sdas' else None)
        folder=self.cache/'trained_handles'/f'{v}_L{h["layer"]}'/key(sig)
        path=folder/'das.pt'
        if path.exists():
            self.stats['train_hit']+=1
            print('[REUSE]',v,'L'+str(h['layer']),method,path,flush=True)
            ck=torch.load(path,map_location='cpu',weights_only=True)
            if ck['signature']!=sig:
                print("[WARNING: IGNORED]", f'Checkpoint signature mismatch: {path}', flush=True)
        else:
            if v not in self.banks:
                self.banks[v]={}
                for split in ('train','cal'):
                    rows=data.read_bank(self.dataset,self.meta,split,'controlled',v)
                    self.banks[v][split]=sdas.prepare(rows,self.tok,self.meta['layout'],self.meta['answer_ids'])
            args.weights=method
            ck=gdas.train_one(self.model,v,handles,self.banks[v],self.meta,args,self.pad,sig,folder)
            self.stats['train']+=1
            print('[CACHE SAVE]',v,'L'+str(h['layer']),method,path,flush=True)
        return dict(ck,basis=ck['basis'].float().to(args.device),sha256=data.sha(path),path=str(path))

    def evaluate(self,v,mode,handles,target):
        hs={d:[handles[d]['sha256'],handles[d]['readout_sha256']] for d in (v,*iff.DESC[v])}
        sig=dict(self.common,readout=self.rsig0,intervention=v,mode=mode,handles=hs,
                 evaluation=evaluation_identity())
        folder=self.cache/'eval'/key(sig)
        checked_stamp(folder/'settings.json',sig)
        mp=folder/'metrics.json'
        metrics = json.loads(mp.read_text()) if mp.exists() else None
        if metrics is not None and iff.joint_metrics_complete(metrics, v):
            self.stats['eval_hit']+=1
        else:
            rows=data.read_bank(self.dataset,self.meta,'test',mode,v)
            if not getattr(self.args, 'full_test', False):
                rows = rows[:200]
            metrics,preds=iff.evaluate_bank(self.model,self.tok,self.meta,rows,v,mode,handles,self.recipients,self.args,self.pad)
            sdas.save_json(mp,metrics)
            self.stats['eval']+=1
        copy_result(mp,target/'metrics.json')
        return metrics
