"""CPU smoke test with a toy tokenizer and a tiny causal model, not Llama."""
import random
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from mcqa_relative_dataset import (BANKS, VARS, COLORS, LETTERS, bank_vars, candidate,
                                   split_groups, validate, scene, token_positions, answer_ids)
from mcqa_relative_sdas import (Subspace, prepare, cache_source, forward_patch, evaluate,
                                train_one, summary_row, save_json, write_summary)


class ToyTokenizer:
    pad_token_id = 0
    def __init__(self):
        self.vocab = {}
    def __call__(self, text, **kwargs):
        ids, offsets = [1], [(0, 0)]
        for m in re.finditer(r'\w+|[^\w\s]', text):
            if m.group() not in self.vocab:
                self.vocab[m.group()] = len(self.vocab) + 2
            ids.append(self.vocab[m.group()]); offsets.append(m.span())
        return {'input_ids': ids, 'offset_mapping': offsets}


class Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(128, 12)
        self.layers = nn.ModuleList([nn.Linear(12, 12) for _ in range(2)])
    def forward(self, input_ids, attention_mask, use_cache, return_dict):
        x = self.emb(input_ids)
        # Position-weighted causal sum; permutation-sensitive.
        weight = torch.arange(1, x.shape[1]+1, device=x.device)[None, :, None] / x.shape[1]
        for layer in self.layers:
            x = layer((x*weight).cumsum(dim=1)/10).tanh()
        return SimpleNamespace(last_hidden_state=x)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Core(); self.lm_head = nn.Linear(12, 128)
        self.config = SimpleNamespace(hidden_size=12)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(1)
    tok = ToyTokenizer(); rng = random.Random(0); group = COLORS[:4]
    example = scene(rng, group); example['query'] = example['objects'][0]
    ex = token_positions(tok, example); layout = ex['layout']; ids = answer_ids(tok, ex)
    counts = {}
    for split, mode in BANKS:
        for var in bank_vars(mode):
            n = 0
            for _ in range(1000):
                p = candidate(rng, rng.choice(split_groups(0)[split]), var, mode, layout)
                if p is not None:
                    validate(p, layout, var, mode); n += 1
            counts[split, mode, var] = n
            assert n > (15 if mode == 'diagnostic' else 200), (split, mode, var, n)
    print('Validated', sum(counts.values()), 'pairs across', len(counts), 'banks')
    # Ensure v2 does not accidentally restore the old downstream/answer filters.
    for var in VARS:
        for mode in ('sensitive', 'invariance'):
            rows = []
            while len(rows) < 1000:
                p = candidate(rng, group, var, mode, layout)
                if p is not None:
                    validate(p, layout, var, mode)
                    rows.append(p)
            if mode == 'sensitive':
                assert any(p['source_values']['AP'] == p['base_values']['AP'] for p in rows) if var != 'AP' else True
                if var in VARS[:4]:
                    assert any(p['y_cf'] == p['base_values']['Y'] for p in rows)
                    assert any(p['y_cf'] != p['base_values']['Y'] for p in rows)
                if var != 'AT':
                    assert any(p['source_values']['AT'] == p['base_values']['AT'] for p in rows)
            else:
                assert all(p['y_cf'] == p['base_values']['Y'] for p in rows)
                assert any(p['source_values']['Y'] == p['base_values']['Y'] for p in rows)
                assert any(p['source_values']['AP'] == p['base_values']['AP'] for p in rows)
    print('Relaxed-policy coverage checks passed')
    assert len(ids)==26
    labels=set()
    for _ in range(1000):
        p=candidate(rng,group,'AT','controlled',layout)
        labels.update(p['base']['labels']); labels.update(p['source']['labels'])
        assert p['base_values']['AT']!=p['source_values']['AT']
    assert labels==set(LETTERS)
    model = ToyModel().eval(); model.requires_grad_(False)
    args = SimpleNamespace(device='cpu', eval_batch_size=4, train_batch_size=4, dim=3,
                           seed=0, epochs=1, lr=.01, loss='full_vocab', model='toy')
    for var in VARS:
        rows = []
        while len(rows) < 8:
            p = candidate(rng, group, var, 'controlled', layout)
            if p:
                p['pair_id'] = str(len(rows)); rows.append(p)
        bank = prepare(rows, tok, layout, ids)
        cache = cache_source(model, model.model.layers, bank, [0], args, 0)
        align = Subspace(48 if var == 'AP' else 12, 3); basis = align.basis()
        out = forward_patch(model, model.model.layers[0], bank, [0, 1], cache[0], basis, var, args, 0)
        targets = torch.tensor([ids[LETTERS.index(rows[i]['y_cf'])] for i in [0, 1]])
        F.cross_entropy(out, targets).backward()
        assert align.weight.grad is not None and torch.isfinite(align.weight.grad).all()
        assert align.weight.grad.abs().sum() > 0, var
        m, preds = evaluate(model, model.model.layers[0], bank, cache[0], basis.detach(), var, args, 0, ids)
        assert m['n'] == 8 and len(preds) == 8
        if var == 'AP':
            with tempfile.TemporaryDirectory() as t:
                ck = train_one(model, model.model.layers, 0, var, {'train':bank,'cal':bank},
                               {'train':cache,'cal':cache}, args, 0, ids, {}, Path(t))
                ck2 = torch.load(Path(t)/'das.pt', weights_only=True)
                assert torch.equal(ck['basis'], ck2['basis'])
                row = summary_row(var, 0, ck, {'controlled':m,'sensitive':m,'invariance':m})
                outdir = Path(t); f = outdir/'trained_handles'/'AP_L0'; f.mkdir(parents=True)
                save_json(f/'metrics.json', {'summary':row}); write_summary(outdir, .05)
                assert (outdir/'cal_iia.png').exists()
        print('OK', var, tuple(cache[0].shape))
    print('CPU mock forward/backward, checkpoint and plot passed')


if __name__ == '__main__':
    main()
