#!/usr/bin/env python3
"""Run only missing configurations; reuse SDAS/GDAS dependencies across the grid."""
import argparse
import json
from pathlib import Path

import torch
import mcqa_dataset_3objects as data
import mcqa_sdas_3objects as sdas
import mcqa_if_3objects as iff
import mcqa_gdas_3objects as gdas
import mcqa_plan_3objects as plan
import mcqa_cache_3objects as caching
from mcqa_plan_3objects import VARS, OBJECT_VARS, METHODS, SUPPORTED_METHODS, key, configs_for, effective_deps, plan_counts


# Legacy code identities verified against the existing 84-configuration run.
# These three files changed evaluation only. Reuse their legacy training/cache
# identity; all dataset/model/training/readout settings still require exact equality.
LEGACY_EVAL_ONLY_CODE = {
    'mcqa_if_3objects': 'b2b39672ace44b49871e5a93e1b47e55e94779d61cc31efc020480ac1168afb4',
    'mcqa_cache_3objects': '9d9e4409d5c71aff205d9895f3141f474bf0a355547886279595e9ae0815958e',
    'grid': '2c416236fe0c610202df3296e214a26188a2fb50d7d8d2842960b35341d48198',
}


def reuse_training_code_identity(dest, common):
    stamp = dest / 'cache' / 'settings.json'
    if not stamp.is_file():
        return common
    old_code = json.loads(stamp.read_text()).get('code', {})
    current = common['code']
    if old_code == current:
        return common
    if set(old_code) != set(current):
        print("[WARNING: IGNORED]", f'Incompatible training code keys: {stamp}', flush=True)
    changed = [k for k in current if old_code[k] != current[k]]
    for k in changed:
        if old_code[k] != LEGACY_EVAL_ONLY_CODE.get(k):
            print("[WARNING: IGNORED]", f'Unverified training code signature change: {k}; {stamp}', flush=True)
    print(f'[WARN] Evaluation-only code changed: {changed}; reusing legacy training/readout cache identity', flush=True)
    return dict(common, code=old_code)


def method_name(method):
    return 'SDAS' if method=='SDAS' else 'GDAS_'+gdas.validate_weights(method)


def run(args):
    root,dataset,dest=map(Path,(args.sdas_root,args.dataset,args.output))
    overrides=plan.overrides_for(args)
    if args.config and any(x is not None for x in overrides.values()):
        raise ValueError('Use --config or layer overrides, not both')
    configs=configs_for(root,args.config,overrides)
    if len(configs)>args.max_configs:
        raise ValueError(f'{len(configs)} configs exceeds --max-configs')
    print('[PLAN]',len(configs),'configs; unique GDAS trainings from empty cache:',plan_counts(configs,args.methods),flush=True)
    for method in args.methods:
        pending=[plan.tag_for(c) for c in configs if not caching.complete(dest/method_name(method)/plan.tag_for(c))]
        print('[PLAN]',method_name(method),'pending configs:',len(pending),'/',len(configs),flush=True)
        if args.plan_only:
            for tag in pending:
                print('  ',tag,flush=True)
    if args.plan_only:
        return
    if dest.resolve() in {root.resolve(),dataset.resolve()}:
        raise ValueError('Use a separate output folder')
    meta=json.loads((dataset/'metadata.json').read_text())
    settings=json.loads((root/'settings.json').read_text())
    if meta['schema']!=data.SCHEMA or settings['schema']!='relative_sdas_v4' or settings['dataset_sha256']!=data.sha(dataset/'metadata.json'):
        raise ValueError('Dataset/SDAS mismatch')
    if any(meta[k]!=settings[k] for k in ('model','dtype')):
        raise ValueError('Model mismatch')
    for k in ('model','dtype','dim','loss','seed'):
        setattr(args,k,settings[k])
    for k in ('epochs','lr','train_batch_size','eval_batch_size'):
        if getattr(args,k) is None:
            setattr(args,k,settings[k])
    if min(args.epochs,args.train_batch_size,args.eval_batch_size,args.batch_size,args.readout_epochs,args.readout_train_size,args.readout_cal_size,args.recipient_pool_size)<1 or args.lr<=0:
        raise ValueError('Invalid hyperparameters')
    from transformers import AutoTokenizer,AutoModelForCausalLM
    tok=AutoTokenizer.from_pretrained(args.model,use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id=tok.eos_token_id
    pad=tok.pad_token_id
    model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=getattr(torch,args.dtype)).to(args.device).eval()
    model.requires_grad_(False)
    revision=getattr(model.config,'_commit_hash',None)
    code={m.__name__:data.sha(Path(m.__file__)) for m in (data,sdas,iff,gdas,plan,caching)}
    code["grid"] = data.sha(Path(__file__))
    common=dict(version=1,dataset_sha256=settings['dataset_sha256'],model=args.model,revision=revision,dtype=args.dtype,seed=args.seed,dim=args.dim,code=code)
    common = reuse_training_code_identity(dest, common)
    rsig0=dict(version=1,dataset_sha256=settings['dataset_sha256'],seed=args.seed,readout_epochs=args.readout_epochs,
               readout_train_size=args.readout_train_size,readout_cal_size=args.readout_cal_size,batch_size=args.batch_size,
               device=args.device,recipient_pool_size=args.recipient_pool_size,no_recipient=False)
    train_sig=dict(common,epochs=args.epochs,lr=args.lr,train_batch_size=args.train_batch_size,
                   eval_batch_size=args.eval_batch_size,loss=args.loss,init=args.init,cal_selection=args.cal_selection,device=args.device)
    cache_dir=dest/'cache'
    caching.checked_stamp(cache_dir/'settings.json',dict(common,training=train_sig,readout=rsig0))
    args.no_recipient=False
    cache=caching.HandleCache(root,dataset,cache_dir,settings,model,tok,meta,args,pad,common,rsig0,train_sig)
    for method in args.methods:
        method_dir=dest/method_name(method)
        method_dir.mkdir(parents=True,exist_ok=True)
        for c in configs:
            tag=plan.tag_for(c)
            out=method_dir/tag
            out.mkdir(exist_ok=True)
            handles={v:cache.get_sdas(v,c[v]) for v in VARS}
            # The layer list is NOT part of this signature: extending the grid is safe.
            request=dict(common,method=method_name(method),config=c,
                         sdas_handles={v:h['sha256'] for v,h in handles.items()},readout=rsig0,training=train_sig)
            caching.checked_stamp(out/'request.json',request)
            if caching.complete(out):
                print('[RESUME CONFIG]',method,tag,flush=True)
                continue
            if method=='SDAS':
                for v in VARS:
                    cache.attach_readout(v,handles[v],True)
            else:
                cache.attach_readout('AT',handles['AT'],True)
                for v in ['AP','Q',*OBJECT_VARS]:
                    handles[v]=cache.get_trained(v,handles[v],handles,method)
                    cache.attach_readout(v,handles[v])
            manifest={}
            for v,h in handles.items():
                manifest[v]=dict(layer=c[v],checkpoint=h['path'],checkpoint_sha256=h['sha256'],
                                 readout=h['readout_path'],readout_sha256=h['readout_sha256'])
            caching.checked_stamp(out/'settings.json',dict(request,handles=manifest))
            results={}
            config_rows=[]
            for v in VARS:
                results[v]={}
                for mode in iff.MODES:
                    if mode=='diagnostic' and v not in ('Q','AP'):
                        continue
                    metrics=cache.evaluate(v,mode,handles,out/v/mode)
                    results[v][mode]=metrics
                    for name,m in metrics.items():
                        config_rows.append(dict(config=tag,**c,intervention=v,dataset=mode,metric=name,**m))
            sdas.write_csv(out/'metrics.csv',config_rows)
            sdas.save_json(out/'metrics.json',results)
            sdas.save_json(out/'complete.json',caching.completion_stamp(out))
            sdas.save_json(dest/'cache_stats.json',cache.stats)
            print('[DONE]',method,tag,cache.stats,flush=True)
        caching.rebuild_summary(method_dir)
    sdas.save_json(dest/'cache_stats.json',cache.stats)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True)
    p.add_argument('--sdas-root',required=True)
    p.add_argument('--sdas-if-root')
    p.add_argument('--output',required=True)
    p.add_argument('--config')
    p.add_argument('--max-configs',type=int,default=1000)
    p.add_argument('--seed',type=int,default=0)
    for v in ('o','q','ap','at'):
        p.add_argument('--'+v+'-layers',nargs='+',type=int)
    p.add_argument('--methods',nargs='+',choices=SUPPORTED_METHODS,default=METHODS)
    p.add_argument('--plan-only',action='store_true')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--init',choices=['random','sdas'],default='random')
    p.add_argument('--cal-selection',choices=['min','iia'],default='min')
    p.add_argument('--epochs',type=int)
    p.add_argument('--lr',type=float)
    p.add_argument('--train-batch-size',type=int)
    p.add_argument('--eval-batch-size',type=int)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--readout-epochs',type=int,default=50)
    p.add_argument('--readout-train-size',type=int,default=1300)
    p.add_argument('--readout-cal-size',type=int,default=520)
    p.add_argument('--recipient-pool-size',type=int,default=1000)
    args=p.parse_args()
    if not args.plan_only:
        plan.ensure_sdas(args)
    run(args)

if __name__=='__main__':
    main()
