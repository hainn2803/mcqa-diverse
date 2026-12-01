"""CPU unit/smoke tests. No Hugging Face model download required."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import csv

import torch
from torch import nn
from mcqa_generation import VARS, ORDER, DESC, generate_dataset, make_pair, PAIR_TYPES, COLORS, OBJECT_PAIRS, unpack
from mcqa_neural_net import Engine
from mcqa_load_randomized import make_bank
from mcqa_train_common import train_handle
from mcqa_eval_core_faithfulness import evaluation
from mcqa_gradual_das import load_handle
import random

class CharTokenizer:
    pad_token_id=0
    def __call__(self,text,**kwargs):
        return {'input_ids':[ord(c)%127+1 for c in text], 'offset_mapping':[(i,i+1) for i in range(len(text))]}
    def decode(self,ids): return ''.join(chr(i-1) for i in ids)

class Block(nn.Module):
    def __init__(self,d):
        super().__init__(); self.linear=nn.Linear(d,d)
    def forward(self,h): return h + torch.tanh(self.linear(h.cumsum(1)/10))

class Backbone(nn.Module):
    def __init__(self,d):
        super().__init__(); self.layers=nn.ModuleList([Block(d) for _ in range(5)]); self.emb=nn.Embedding(128,d)
    def forward(self,input_ids,**kwargs):
        h=self.emb(input_ids)
        for layer in self.layers: h=layer(h)
        return SimpleNamespace(last_hidden_state=h)

class MockModel(nn.Module):
    def __init__(self,d):
        super().__init__(); self.model=Backbone(d); self.lm_head=nn.Linear(d,128)


def smoke():
    torch.set_num_threads(1)
    engine=Engine.__new__(Engine)
    engine.device=torch.device('cpu'); engine.hidden=8; engine.tok=CharTokenizer(); engine.output_space='az'
    engine.model=MockModel(8).eval().requires_grad_(False); engine.layers=engine.model.model.layers
    engine.label_ids=torch.tensor([ord(c)+1 for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'])
    with tempfile.TemporaryDirectory() as tmp:
        generate_dataset(Path(tmp)/'dataset', train_rows=30, cal_rows=20, test_rows=20)
        args=SimpleNamespace(root=tmp,data_path=str(Path(tmp)/'dataset'),model='mock',dtype='fp32',output_space='az',seed=0,clean_filter=False,
            train_size=4,cal_size=4,test_size=4,epochs=1,readout_epochs=2,dim=2,lr=.01,train_batch_size=2,
            batch_size=2,readout_train_size=8,readout_val_size=4,force=False,method='standard',loss=[0]*6,test_modes='mixed,sensitive,controlled')
        config=dict(C1=0,C2=1,C_chosen=2,AP=3,AT=4)
        cache={}
        def bank(v,split,mode,n):
            key=(v,split,mode,n)
            if key not in cache: cache[key]=make_bank(engine,args,split,v,mode,n)
            return cache[key]
        def train_banks(v): return bank(v,'train','controlled',4),bank(v,'cal','controlled',4),bank(v,'test','mixed',4)
        sd={}
        for v in ORDER:
            sd[v]=train_handle(engine,args,v,config,train_banks(v),{})
        args.method='222222'; args.loss=[2]*6
        gd={}
        for v in ORDER:
            gd[v]=train_handle(engine,args,v,config,train_banks(v),{d:gd[d] for d in DESC[v]})
        assert gd['AT']==sd['AT']
        assert load_handle(gd['C1'],engine.device)['basis'].shape==(8,2)
        assert load_handle(gd['AP'],engine.device)['basis'].shape==(32,2)
        for method,paths in [('standard',sd),('222222',gd)]:
            args.method=method
            evaluation(engine,args,config,paths,bank)
        results=list(Path(tmp).rglob('metrics.csv'))
        assert len(results)==2
        for result in results:
            with result.open() as f:
                rows=list(csv.DictReader(f))
            assert {r['family'] for r in rows}=={'correctness','mediator','restoration'}
            assert {r['dataset'] for r in rows}=={'mixed','sensitive','controlled'}
            for r in rows:
                assert not any(x in r['metric'] for x in ('selected','preservation','selector','_sensitive','joint_including'))
                assert r['metric']!=''
            c1={r['metric'] for r in rows if r['intervention']=='C1'}
            for d in DESC['C1']:
                assert {f'{d}_after_C1',f'Y_via_{d}_replay',f'Y_restored_via_{d}'} <= c1
        print('Mock training, shared AT resume, and all evaluation modes passed.')

def test():
    rng = random.Random(0)
    for pair_type in PAIR_TYPES:
        for i in range(100):
            pair = make_pair(rng, rng.sample(list(COLORS), 4), pair_type, i)
            b, s = unpack(pair['base']), unpack(pair['source'])
            assert (b.object_1, b.object_2) == (s.object_1, s.object_2)
            assert b.object_1 != b.object_2
            for side in ('base','source'):
                scene = unpack(pair[side])
                prompt, spans = scene.render()
                assert prompt[slice(*spans['C1'][0])] == scene.color_1
                assert prompt[slice(*spans['C2'][0])] == scene.color_2
                for v, obj in [('C1', scene.object_1), ('C2', scene.object_2)]:
                    a, _ = spans[v][0]
                    assert prompt[:a].endswith(f'The {obj} is ')
                assert prompt[slice(*spans['C_chosen'][0])] == '?'
                assert [prompt[slice(*span)] for span in spans['AP']] == list(scene.options)
            for var in VARS:
                assert pair['targets'][var]['Y'] == pair['targets'][var]['AT']
    print('SCM and token span tests passed.')


if __name__ == '__main__':
    test()
    smoke()
