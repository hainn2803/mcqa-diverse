"""CPU gradient equivalence and frozen downstream smoke test."""
import random
import tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from test_mcqa_relative import ToyModel,ToyTokenizer
from mcqa_relative_dataset import VARS,OBJECT_VARS,LETTERS,COLORS,scene,token_positions,answer_ids,candidate
from mcqa_relative_sdas import prepare,cache_source,Subspace
from mcqa_relative_if import DESC,classes,projected,label_tensor,forward as frozen_forward
from mcqa_relative_gdas import forward,batch_loss,active_weights,loss_y,train_one

def main():
    torch.set_num_threads(1); torch.manual_seed(0); rng=random.Random(0)
    tok=ToyTokenizer(); group=COLORS[:4]; s=scene(rng,group); s['query']=s['objects'][0]
    x=token_positions(tok,s); layout=x['layout']; ids=answer_ids(tok,x)
    meta=dict(layout=layout,answer_ids=ids)
    model=ToyModel().eval(); model.model.layers=nn.ModuleList([nn.Linear(12,12) for _ in range(4)])
    model.requires_grad_(False)
    config=dict.fromkeys(OBJECT_VARS,0); config.update(Q=1,AP=2,AT=3)
    args=SimpleNamespace(device='cpu',eval_batch_size=4,train_batch_size=4,dim=3,seed=0,epochs=1,lr=.01,loss='full_vocab',model='toy',weights='222222',init='random',cal_selection='min')
    handles={}
    for v in VARS:
        handles[v]=dict(layer=config[v],basis=Subspace(48 if v=='AP' else 12,3).basis().detach(),readout=dict(W=torch.randn(len(classes(v,layout)),3),b=torch.randn(len(classes(v,layout)))))
    for v in ['AP','Q',*OBJECT_VARS]:
        rows=[]
        while len(rows)<8:
            p=candidate(rng,group,v,'controlled',layout)
            if p:
                p['pair_id']=str(len(rows)); rows.append(p)
        bank=prepare(rows,tok,layout,ids); ix=[0,1,2,3]; rr=rows[:4]; base=[b['base'] for b in bank[:4]]
        donor=cache_source(model,model.model.layers,bank,[config[v]],args,0)[config[v]][ix]
        align=Subspace(48 if v=='AP' else 12,3); current=dict(handles); current[v]=dict(handles[v],basis=align.basis())
        weights=active_weights(v,args.weights)
        val,_=batch_loss(model,bank,ix,donor,current,v,weights,meta,args,0,True)
        g=align.weight.grad.clone(); assert g.abs().sum()>0 and torch.isfinite(g).all(),v
        align.zero_grad(); current[v]=dict(handles[v],basis=align.basis())
        logits,states=forward(model,base,current,tuple(weights),{v:donor},'cpu',0,rr)
        target=torch.tensor([LETTERS.index(p['y_cf']) for p in rr]); loss=loss_y(logits,target,ids,args.loss)
        for d,(wm,wr) in weights.items():
            replay,_=forward(model,base,current,(),{d:states[d]},'cpu',0,rr)
            loss=loss+wm*loss_y(replay,target,ids,args.loss)
            ro=projected(states[d],current[d],d)@current[d]['readout']['W'].T+current[d]['readout']['b']
            loss=loss+wr*F.cross_entropy(ro,label_tensor(rr,d,'targets',layout,'cpu',rr))
        loss.backward()
        assert abs(val-float(loss.detach()))<1e-4
        assert torch.allclose(g,align.weight.grad,atol=1e-5,rtol=1e-4),v
        assert all(p.grad is None for p in model.parameters())
        with torch.no_grad():
            a,ast=forward(model,base,current,tuple(weights),{v:donor},'cpu',0,rr)
            b,bst=frozen_forward(model,base,current,tuple(weights),{v:donor},'cpu',0,rr)
            assert torch.equal(a,b) and all(torch.equal(ast[d],bst[d]) for d in weights)
        if v=='Q':
            with tempfile.TemporaryDirectory() as tmp:
                ck=train_one(model,v,handles,{'train':bank,'cal':bank},meta,args,0,{'toy':True},Path(tmp))
                ck2=train_one(model,v,handles,{'train':bank,'cal':bank},meta,args,0,{'toy':True},Path(tmp))
                assert torch.equal(ck['basis'],ck2['basis'])
        print('PASS',v, 'gradient equivalent to naive GDAS, frozen model, matching IF hooks')

if __name__=='__main__': main()
