"""Frozen Llama model and forward hooks."""
import torch
from torch.nn import functional as F

from mcqa_generation import LETTERS, VARS, unpack
from mcqa_utils import batches

def encode(tokenizer, scene):
    prompt, spans=scene.render()
    tok=tokenizer(prompt,return_offsets_mapping=True,add_special_tokens=True)
    positions={}
    for v in VARS:
        positions[v]=[]
        for a,b in spans[v]:
            hits=[i for i,(lo,hi) in enumerate(tok['offset_mapping']) if hi>lo and lo<b and hi>a]
            if not hits: raise ValueError(f'No token for {v}: {prompt[a:b]!r}')
            positions[v].append(hits[-1])
    # Final token, not last occurrence of an answer letter or color.
    positions['AT']=[len(tok['input_ids'])-1]
    return {'ids':tok['input_ids'],'positions':positions}


class Engine:
    def __init__(self, args):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.device=torch.device(args.device)
        dtype={'bf16':torch.bfloat16,'fp32':torch.float32,'fp16':torch.float16}[args.dtype]
        self.tok=AutoTokenizer.from_pretrained(args.model,use_fast=True)
        self.tok.pad_token=self.tok.eos_token
        self.model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=dtype,device_map={'':args.device}).eval()
        self.model.requires_grad_(False)
        self.layers=self.model.model.layers
        self.hidden=self.model.config.hidden_size
        self.output_space=args.output_space
        self.label_ids=[]
        for letter in LETTERS:
            ids=self.tok(letter,add_special_tokens=False)['input_ids']
            if len(ids)!=1: raise ValueError(f'{letter} is not one token: {ids}')
            self.label_ids.append(ids[0])
        assert len(set(self.label_ids))==26
        self.label_ids=torch.tensor(self.label_ids,device=self.device)

    def encode_pairs(self, pairs):
        return [(encode(self.tok,unpack(p['base'])),encode(self.tok,unpack(p['source']))) for p in pairs]

    def collate(self, examples):
        width=max(len(e['ids']) for e in examples)
        ids=[]; mask=[]; pos={v:[] for v in VARS}
        for e in examples:
            pad=width-len(e['ids'])
            ids.append([self.tok.pad_token_id]*pad+e['ids'])
            mask.append([0]*pad+[1]*len(e['ids']))
            for v in VARS:
                pos[v].append([x+pad for x in e['positions'][v]])
        return (torch.tensor(ids,device=self.device),torch.tensor(mask,device=self.device),
                {v:torch.tensor(p,device=self.device) for v,p in pos.items()})

    def forward(self, examples, capture=None, patch=None, logits=True):
        """patch[var]=(layer, basis, donor_flat). capture[var]=layer.
        Patches and captures at the same block are processed in causal order.
        GDAS configurations require strictly increasing layers along all graph edges.
        """
        capture=capture or {}; patch=patch or {}
        ids,mask,pos=self.collate(examples)
        row=torch.arange(len(ids),device=self.device)[:,None]
        out_states={}; handles=[]
        layers=sorted(set(capture.values())|{p[0] for p in patch.values()})
        def make_hook(layer):
            def hook(module, inputs, output):
                h=output[0] if isinstance(output,tuple) else output
                for v in VARS:
                    if v not in patch or patch[v][0]!=layer: continue
                    _,Q,donor=patch[v]
                    current=h[row,pos[v]].float().reshape(len(ids),-1)
                    delta=((donor.to(self.device).float()-current)@Q)@Q.T
                    updated=(current+delta).reshape(len(ids),pos[v].shape[1],-1).to(h.dtype)
                    h=h.clone(); h[row,pos[v]]=updated
                for v,L in capture.items():
                    if L==layer: out_states[v]=h[row,pos[v]].float().reshape(len(ids),-1)
                return (h,)+output[1:] if isinstance(output,tuple) else h
            return hook
        try:
            for L in layers: handles.append(self.layers[L].register_forward_hook(make_hook(L)))
            result=self.model.model(input_ids=ids,attention_mask=mask,
                    position_ids=(mask.cumsum(-1)-1).clamp_min(0),use_cache=False,return_dict=True)
            y=None
            if logits:
                final=result.last_hidden_state[:,-1]
                y=self.model.lm_head(final).float()
                if self.output_space=='az': y=y[:,self.label_ids]
            return y,out_states
        finally:
            for h in handles: h.remove()

    def y_loss(self,logits,target):
        if self.output_space=='full': target=self.label_ids[target]
        return F.cross_entropy(logits,target)

    def correct(self,logits,target):
        pred=logits.argmax(-1)
        if self.output_space=='az': return pred==target
        letters=[self.tok.decode([int(t)]).strip().upper() for t in pred.detach().cpu()]
        return torch.tensor([p==LETTERS[int(t)] for p,t in zip(letters,target.detach().cpu())],device=self.device)

    @torch.no_grad()
    def collect(self, examples, var, layer, bs):
        states=[]
        for ix in batches(len(examples),bs):
            _,s=self.forward([examples[i] for i in ix],capture={var:layer},logits=False)
            states.append(s[var].cpu())
        return torch.cat(states)
