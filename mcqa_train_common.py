"""Checkpointing, calibration, readout fitting, and shared training loop."""
import hashlib
import itertools
from pathlib import Path
import torch
from torch.nn import functional as F

from mcqa_generation import VARS, DESC
from mcqa_utils import seed_all, stable_seed, save_torch, write_csv
from mcqa_gradual_das import Subspace, weights, get_y, readout_logits, load_handle, fit_readout, handle_path, readout_path
from mcqa_eval_core_faithfulness import metrics
from mcqa_load_randomized import dataset_stamp

def standard_loss(engine, base, var, layer, Q, donor, target):
    # SDAS: direct output cross entropy only.
    patch = {var: (layer, Q, donor)}
    logits, _ = engine.forward(base, patch=patch)
    return engine.y_loss(logits, target)


def gradual_loss(engine, base, bank, indices, var, layer, Q, donor,
                 target, dependencies, loss_weights):
    # GDAS: direct output + frozen downstream replay and readout losses.
    capture = {}
    for downstream, handle in dependencies.items():
        capture[downstream] = handle['layer']
    patch = {var: (layer, Q, donor)}
    logits, generated = engine.forward(base, capture=capture, patch=patch)
    loss = engine.y_loss(logits, target)
    for downstream, handle in dependencies.items():
        lambda_med, lambda_readout = loss_weights[downstream]
        if lambda_med > 0:
            replay_patch = {downstream: (handle['layer'], handle['basis'], generated[downstream])}
            replay_logits, _ = engine.forward(base, patch=replay_patch)
            loss = loss + lambda_med * engine.y_loss(replay_logits, target)
        if lambda_readout > 0:
            readout = readout_logits(generated[downstream], handle)
            mediator_target = bank.targets[var][downstream][indices].to(engine.device)
            loss = loss + lambda_readout * F.cross_entropy(readout, mediator_target)
    return loss


def train_handle(engine,args,var,config,banks,dep_paths):
    layer=config[var]; path=handle_path(args.root,args.method,args.seed,var,config)
    # AT is literally shared with SDAS. Stage-local training settings permit exact reuse.
    signature={'version':4,'dataset':{split:dataset_stamp(args,split) for split in ('train','cal','test')},'model':args.model,'dtype':args.dtype,'output_space':args.output_space,
               'seed':args.seed,'var':var,'layer':layer,'dim':args.dim,'epochs':args.epochs,'lr':args.lr,
               'train_size':args.train_size,'cal_size':args.cal_size,'train_batch_size':args.train_batch_size,
               'batch_size':args.batch_size,'readout_epochs':args.readout_epochs,'clean_filter':args.clean_filter,
               'readout_train_size':getattr(args,'readout_train_size',1300),'readout_val_size':getattr(args,'readout_val_size',520),
               'test_size':args.test_size,'skip_handle_test':getattr(args,'skip_handle_test',False),
               'weights':weights(args,var),'deps':{v:hashlib.sha256(p.read_bytes() + readout_path(p, v).read_bytes()).hexdigest() for v,p in dep_paths.items()}}
    if path.exists() and (not args.force or (var == 'AT' and args.method != 'standard')):
        old=torch.load(path,map_location='cpu',weights_only=False)
        if old.get('signature') == signature and readout_path(path, var).exists():
            print(f'[RESUME] {path}',flush=True); return path
        raise RuntimeError(f'Checkpoint settings changed: {path}. Use --force or another --root.')
    if var == "AT" and args.method != "standard":
        raise FileNotFoundError(f"Train SDAS AT first: {path}")
    train,cal,test=banks
    deps={v:load_handle(p,engine.device) for v,p in dep_paths.items()}
    loss_weights = weights(args, var)
    active = {}
    for downstream, handle in deps.items():
        if any(loss_weights[downstream]):
            active[downstream] = handle
    # Same seed, initialization and epoch permutations for SDAS/GDAS.
    seed_all(stable_seed(args.seed,var,layer,'alignment'))
    align=Subspace(engine.hidden*(4 if var=='AP' else 1),args.dim).to(engine.device)
    opt=torch.optim.Adam(align.parameters(),lr=args.lr)
    tr_src=engine.collect(train.source,var,layer,args.batch_size)
    ca_src=engine.collect(cal.source,var,layer,args.batch_size)
    best_score=-1
    for ep in range(1,args.epochs+1):
        perm=torch.randperm(len(train),generator=torch.Generator().manual_seed(stable_seed(args.seed,var,ep))).tolist()
        total=0
        for start in range(0, len(perm), args.train_batch_size):
            ix = perm[start:start + args.train_batch_size]
            b=[train.base[i] for i in ix]; target=get_y(engine,train,ix,var)
            opt.zero_grad(set_to_none=True); Q=align.basis()
            if args.method == 'standard':
                loss = standard_loss(engine, b, var, layer, Q, tr_src[ix], target)
            else:
                loss = gradual_loss(engine, b, train, ix, var, layer, Q,
                                    tr_src[ix], target, active, loss_weights)
            loss.backward(); opt.step(); total+=loss.item()*len(ix)
        with torch.no_grad(): Q=align.basis().detach()
        m=metrics(engine,cal,var,layer,Q,ca_src,active,args.batch_size,active_weights=loss_weights)
        enabled=[m['direct_iia']]
        for d in active:
            med,ro=loss_weights[d]
            if med: enabled.append(m[f'Y_via_{d}_replay'])
            if ro: enabled.append(m[f'{d}_after_{var}'])
        score=min(enabled)
        print(f'[{args.method} {var} L{layer} epoch {ep}] loss={total/len(train):.4f} cal_iia={m["direct_iia"]:.4f} score={score:.4f}',flush=True)
        if score>best_score:
            best_score=score; best_epoch=ep; best_Q=Q.clone(); best_metrics=m
    W,b,ro_acc=fit_readout(engine,args,var,layer,best_Q,train,cal)
    test_iia=None; clean_base_acc=None; clean_source_acc=None
    if test is not None:
        te_src=engine.collect(test.source,var,layer,args.batch_size)
        test_iia=metrics(engine,test,var,layer,best_Q,te_src,{},args.batch_size)['direct_iia']
        with torch.no_grad():
            te_base=engine.collect(test.base,var,layer,args.batch_size)
            for side,states in [('base',te_base),('source',te_src)]:
                pred=((states.to(engine.device)@best_Q)@W.T+b).argmax(-1).cpu()
                acc=(pred==getattr(test,side+'_values')[var]).float().mean().item()
                if side=='base': clean_base_acc=acc
                else: clean_source_acc=acc
    save_torch(readout_path(path, var), {f'W_{var}': W.cpu(), f'b_{var}': b.cpu(), 'val_acc': ro_acc})
    save_torch(path,{'signature':signature,'variable':var,'layer':layer,'token_position':{'C1':'object_1_color','C2':'object_2_color','C_chosen':'question_mark','AP':['color_0','color_1','color_2','color_3'],'AT':'last_token'}[var],
                     'basis':best_Q.cpu(),'cal_iia':best_metrics['direct_iia'],'test_iia':test_iia,
                     'best_epoch':best_epoch,'readout_val_acc':ro_acc,'clean_base_acc':clean_base_acc,'clean_source_acc':clean_source_acc,'cal_score':best_score,'cal_metrics':best_metrics})
    return path


def parse_layers(s,n):
    if s=='all': return list(range(n))
    result=[]
    for t in s.split(','):
        if '-' in t:
            lo,hi=map(int,t.split('-')); result.extend(range(lo,hi+1))
        else: result.append(int(t))
    result=sorted(set(result))
    if not result or min(result)<0 or max(result)>=n: raise ValueError(f'Bad layer list {s}; model has {n} layers')
    return result


def valid_configs(layers):
    for row in itertools.product(*(layers[v] for v in VARS)):
        c=dict(zip(VARS,row))
        if max(c['C1'],c['C2'])<c['C_chosen']<c['AP']<c['AT']:
            yield c


def summary(root,method,seed):
    root=Path(root)
    folder=root/(f'sdas_seed_{seed}' if method=='standard' else f'gdas_{method}_seed_{seed}')
    files = list((folder / 'trained_handles').rglob('das_*.pt'))
    if method != 'standard':
        files += list((root / f'sdas_seed_{seed}' / 'trained_handles').glob('AT_L*/das_at.pt'))
    rows=[]
    for p in sorted(files):
        h=torch.load(p,map_location='cpu',weights_only=False)
        r={k:h[k] for k in ('variable','layer','cal_iia','test_iia','best_epoch','readout_val_acc','clean_base_acc','clean_source_acc','cal_score')}
        r.update({f'cal_{k}':val for k,val in h['cal_metrics'].items()})
        r['checkpoint']=str(p); rows.append(r)
    write_csv(folder/'summary.csv',rows)


def select_layers(args,engine):
    result={}
    for v in VARS:
        s=getattr(args,v+'_layers')
        if s!='auto': result[v]=parse_layers(s,len(engine.layers)); continue
        folder=Path(args.root)/f'sdas_seed_{args.seed}'/'trained_handles'
        scores=[]
        for p in folder.glob(f'{v}_L*/das_{v.lower()}.pt'):
            h=torch.load(p,map_location='cpu',weights_only=False)
            scores.append((h['layer'],h['cal_iia']))
        if not scores: raise RuntimeError(f'No SDAS checkpoints for automatic layer selection: {v}')
        best=max(s for _,s in scores)
        selected=sorted([(L,s) for L,s in scores if s>=best-args.margin-1e-8],key=lambda x:(-x[1],x[0]))
        if args.top_k: selected=selected[:args.top_k]
        result[v]=sorted(L for L,_ in selected)
    return result
