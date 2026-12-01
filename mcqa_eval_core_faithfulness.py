"""Original IF metrics: marginal/joint correctness, mediator replay, restoration."""
from pathlib import Path
import torch

from mcqa_generation import VARS, DESC
from mcqa_utils import batches, write_csv
from mcqa_gradual_das import readout_logits, get_y, load_handle

def metrics(engine,bank,var,layer,Q,donors,deps,bs,eval_all=False,own_handle=None,active_weights=None):
    """Direct and joint correctness, clean readouts, mediator replay and restoration."""
    counts={}; sizes={}
    def add(name,val,mask=None):
        if mask is not None: val=val[mask]
        counts[name]=counts.get(name,0)+int(val.sum()); sizes[name]=sizes.get(name,0)+len(val)
    with torch.no_grad():
        for ix in batches(len(bank),bs):
            b=[bank.base[i] for i in ix]; s=[bank.source[i] for i in ix]
            target=get_y(engine,bank,ix,var)
            base_y=bank.base_values['Y'][ix].to(engine.device)
            patch={var:(layer,Q,donors[ix])}
            cap={d:h['layer'] for d,h in deps.items()}
            if own_handle is not None: cap[var]=layer
            y,generated=engine.forward(b,capture=cap,patch=patch)
            direct=engine.correct(y,target)
            add('Y_after_'+var,direct); add('direct_iia',direct)
            joint=direct.clone()
            clean={}; src={}
            if eval_all:
                by,clean=engine.forward(b,capture=cap)
                sy,src=engine.forward(s,capture=cap)
                add('clean_base_acc',engine.correct(by,base_y)); add('clean_source_acc',engine.correct(sy,bank.source_values['Y'][ix].to(engine.device)))
            if own_handle is not None:
                own=readout_logits(generated[var],own_handle).argmax(-1)==bank.targets[var][var][ix].to(engine.device)
                add(f'{var}_after_{var}',own); joint &= own
                add(f'{var}_clean_base',readout_logits(clean[var],own_handle).argmax(-1)==bank.base_values[var][ix].to(engine.device))
                add(f'{var}_clean_source',readout_logits(src[var],own_handle).argmax(-1)==bank.source_values[var][ix].to(engine.device))
            for d,h in deps.items():
                expected=bank.targets[var][d][ix].to(engine.device)
                correct=readout_logits(generated[d],h).argmax(-1)==expected
                add(f'{d}_after_{var}',correct); joint &= correct
                if active_weights is None or active_weights[d][0]:
                    y_replay,_=engine.forward(b,patch={d:(h['layer'],h['basis'],generated[d])})
                    add(f'Y_via_{d}_replay',engine.correct(y_replay,target))
                if eval_all:
                    y_restore,_=engine.forward(b,patch={**patch,d:(h['layer'],h['basis'],clean[d])})
                    restored=engine.correct(y_restore,base_y)
                    add(f'Y_restored_via_{d}',restored)
                    add(f'{d}_clean_base',readout_logits(clean[d],h).argmax(-1)==bank.base_values[d][ix].to(engine.device))
                    add(f'{d}_clean_source',readout_logits(src[d],h).argmax(-1)==bank.source_values[d][ix].to(engine.device))
            add('joint',joint)
    return {k:counts[k]/sizes[k] for k in counts if sizes[k]}


def evaluation(engine,args,config,paths,banks):
    root=Path(args.root)/(f'sdas_seed_{args.seed}' if args.method=='standard' else f'gdas_{args.method}_seed_{args.seed}')
    tag='_'.join(f'{v}{config[v]}' for v in VARS)
    dest=root/'evaluation'/tag
    handles={v:load_handle(p,engine.device) for v,p in paths.items()}
    rows=[]
    for var in VARS:
        h=handles[var]; deps={d:handles[d] for d in DESC[var]}
        for mode in args.test_modes.split(','):
            bank=banks(var,'test',mode,args.test_size)
            donors=engine.collect(bank.source,var,h['layer'],args.batch_size)
            result=metrics(engine,bank,var,h['layer'],h['basis'],donors,deps,args.batch_size,True,own_handle=h)
            for metric, val in result.items():
                if metric == 'direct_iia':
                    continue
                if metric == 'joint':
                    nodes = '_'.join([var] + list(DESC[var]) + ['Y'])
                    metric = f'Joint_{nodes}_after_{var}'
                family='correctness'
                if metric.startswith('Y_via_'): family='mediator'
                if metric.startswith('Y_restored_via_'): family='restoration'
                rows.append({**config,'method':args.method,'seed':args.seed,'family':family,'intervention':var,'dataset':mode,'metric':metric,'value':val,'n_pairs':len(bank)})
            print(f'[EVAL] {tag} {var} {mode} IIA={result["direct_iia"]:.4f} joint={result["joint"]:.4f}',flush=True)
            write_csv(dest/'metrics.csv',rows)
