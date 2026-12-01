"""Shared DAS basis, projected readout and checkpoint helpers."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

from mcqa_generation import CLASSES, DESC
from mcqa_utils import seed_all, stable_seed, batches, save_torch, write_csv
from mcqa_load_randomized import shared_readout_bank

class Subspace(nn.Module):
    def __init__(self,d,k):
        super().__init__()
        self.raw=nn.Parameter(torch.linalg.qr(torch.randn(d,k),mode='reduced').Q)
    def basis(self):
        return torch.linalg.qr(self.raw,mode='reduced').Q


def weights(args,var):
    if args.method=='standard': return {}
    desc=DESC[var]
    result={}
    for i,d in enumerate(desc):
        # immediate downstream, then more distant descendants
        result[d]=(args.loss[2*i],args.loss[2*i+1])
    return result


def readout_logits(state,h):
    return (state@h['basis'])@h['W'].T+h['b']


def load_handle(path,device):
    d=torch.load(path,map_location='cpu',weights_only=False)
    readout = torch.load(readout_path(path, d['variable']), map_location='cpu', weights_only=False)
    var = d['variable']
    d['W'] = readout[f'W_{var}'].to(device)
    d['b'] = readout[f'b_{var}'].to(device)
    d['basis'] = d['basis'].to(device)
    return d


def get_y(engine,bank,idx,var): return bank.targets[var]['Y'][idx].to(engine.device)


def fit_readout(engine,args,var,layer,Q,train,cal):
    seed_all(stable_seed(args.seed,var,layer,'readout'))
    def projected(split):
        examples,values=shared_readout_bank(engine,args,split)
        x=engine.collect(examples,var,layer,args.batch_size).to(engine.device)@Q
        return x,values[var].to(engine.device)
    x,y=projected('train'); xv,yv=projected('cal')
    mean=x.mean(0); scale=x.std(0,unbiased=False).clamp_min(1e-4)
    x=(x-mean)/scale; xv=(xv-mean)/scale
    head=nn.Linear(Q.shape[1],CLASSES[var]).to(engine.device)
    opt=torch.optim.AdamW(head.parameters(),lr=.01,weight_decay=.01)
    best=-1
    for ep in range(args.readout_epochs):
        perm=torch.randperm(len(x),device=engine.device)
        for idx in perm.split(256):
            opt.zero_grad(); F.cross_entropy(head(x[idx]),y[idx]).backward(); opt.step()
        with torch.no_grad():
            acc=(head(xv).argmax(-1)==yv).float().mean().item()
            if acc>best:
                best=acc; W=(head.weight/scale).detach().clone(); b=(head.bias-W@mean).detach().clone()
    return W,b,best


def handle_path(root, method, seed, var, config):
    if method == 'standard' or var == 'AT':
        folder = Path(root) / f'sdas_seed_{seed}' / 'trained_handles'
        name = f'{var}_L{config[var]}'
    else:
        folder = Path(root) / f'gdas_{method}_seed_{seed}' / 'trained_handles'
        parts = [f'{var}_L{config[var]}']
        for downstream in DESC[var]:
            parts.append(f'{downstream}_L{config[downstream]}')
        name = '_'.join(parts)
    return folder / name / f'das_{var.lower()}.pt'


def readout_path(path, var):
    return path.parent / f'{var.lower()}_readout_LogisticRegression.pt'
