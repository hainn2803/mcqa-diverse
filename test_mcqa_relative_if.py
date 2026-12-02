"""CPU tests of frozen IF evaluator and recipient counterfactual targets."""
import random
import tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from test_mcqa_relative import ToyModel,ToyTokenizer
from mcqa_relative_dataset import VARS,OBJECT_VARS,COLORS,scene,token_positions,answer_ids,candidate,values,validate
from mcqa_relative_if import (DESC,classes,fit_readout,evaluate_bank,encode,choose_recipient,ordered,forward)


def main():
    torch.set_num_threads(1); torch.manual_seed(0)
    rng=random.Random(0); tok=ToyTokenizer(); group=COLORS[:4]
    s=scene(rng,group); s['query']=s['objects'][0]
    x=token_positions(tok,s); layout=x['layout']; ids=answer_ids(tok,x)
    meta=dict(layout=layout,answer_ids=ids)
    model=ToyModel().eval(); model.model.layers=nn.ModuleList([nn.Linear(12,12) for _ in range(4)])
    model.requires_grad_(False)
    args=SimpleNamespace(device='cpu',batch_size=8,seed=0,readout_epochs=3,no_recipient=False)
    config={v:0 for v in OBJECT_VARS}; config.update(Q=1,AP=2,AT=3)
    assert ordered(config)
    pools={}
    for split in ('train','cal','test'):
        pool=[]
        for i in range(350):
            s=scene(rng,group); s['query']=s['objects'][i%4]
            pool.append((s,encode(tok,s,meta),values(s,layout)))
        pools[split]=pool
    handles={}
    with tempfile.TemporaryDirectory() as tmp:
        for v in VARS:
            dim=48 if v=='AP' else 12
            h=dict(layer=config[v],basis=torch.linalg.qr(torch.randn(dim,3)).Q)
            path=Path(tmp)/(v+'.pt')
            h['readout']=fit_readout(model,v,h,pools,meta,args,0,path,{'var':v})
            again=fit_readout(model,v,h,pools,meta,args,0,path,{'var':v})
            assert torch.equal(again['W'],h['readout']['W'])
            handles[v]=h
        n_banks=0
        for var in VARS:
            modes=['controlled','sensitive','invariance']
            if var=='Q': modes+=['diagnostic']
            if var=='AP': modes+=['diagnostic']
            for mode in modes:
                rows=[]
                while len(rows)<16:
                    p=candidate(rng,group,var,mode,layout)
                    if p is None: continue
                    validate(p,layout,var,mode); p['pair_id']=str(len(rows)); rows.append(p)
                m,preds=evaluate_bank(model,tok,meta,rows,var,mode,handles,pools['test'],args,0)
                assert len(preds)==len(rows) and m['joint']['n']==len(rows)
                for d in DESC[var]:
                    for same in (False,True):
                        r=choose_recipient(pools['test'],rows[0],d,same,rng)
                        assert (r[2][d]==rows[0]['targets'][d])==same
                        target=values(r[0],layout,{d:rows[0]['targets'][d]})['Y']
                        assert (target==r[2]['Y'])==same
                        name=f'Y_after_{d}_replay_recipient_'+('same' if same else 'different')
                        assert m[name]['n']==len(rows)
                    assert m[f'Y_via_{d}_replay']['n']==len(rows)
                    assert m[f'Y_restored_via_{d}']['n']==len(rows)
                for name,item in m.items():
                    if name.endswith('__cf_changed'):
                        parent=name.removesuffix('__cf_changed')
                        a=item; b=m[parent+'__cf_unchanged']; full=m[parent]
                        assert a['n']+b['n']==full['n'] and a['correct']+b['correct']==full['correct']
                if mode.startswith('invariance'): assert m['direct_iia__cf_changed']['n']==0
                n_banks+=1
        # Capturing AT and replaying the very same AT vector must reproduce the clean logits.
        e=[pools['test'][0][1],pools['test'][1][1]]
        log,states=forward(model,e,handles,['AT'],{},'cpu',0)
        patched,_=forward(model,e,handles,[],{'AT':states['AT']},'cpu',0)
        assert torch.allclose(log,patched)
        print('IF CPU smoke passed:',n_banks,'banks; all seven handles; readout save/load, replay, restoration, recipients, subgroup accounting')

if __name__=='__main__': main()
