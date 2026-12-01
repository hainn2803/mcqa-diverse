#!/usr/bin/env python3
"""FP-only controlled SDAS from saved dataset banks. Requires dataset and full-vector modules alongside.
Independent subspace per decoder block; no GDAS or mediator/AP supervision.
"""
import argparse
import csv
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from diverse_objects_fp_full_vector import (
    LETTERS, batches, encode_batch, answer_ids, predict,
    hidden, replace_hidden, cache_hook, save_jsonl, plot_heatmap,
)

from diverse_objects_fp_dataset import load_dataset, check_output


class FPSubspace(nn.Module):
    def __init__(self, hidden_size, dim):
        super().__init__()
        initial = torch.randn(hidden_size, dim, dtype=torch.float32)
        q, _ = torch.linalg.qr(initial, mode='reduced')
        self.weight = nn.Parameter(q.contiguous())

    def basis(self):
        q, _ = torch.linalg.qr(self.weight, mode='reduced')
        return q

    def forward(self, base, source):
        q = self.basis()
        delta = source.float() - base.float()
        patch = (delta @ q) @ q.T
        return (base.float() + patch).to(base.dtype)


def train_hook(handle, donor, indices):
    def hook(module, inputs, output):
        h = hidden(output)
        rows = torch.arange(h.shape[0], device=h.device)
        idx = indices.to(h.device)
        updated = h.clone()
        updated[rows, idx] = handle(h[rows, idx], donor.to(h.device))
        return replace_hidden(output, updated)
    return hook


@torch.no_grad()
def cache_bank(model, tokenizer, device, blocks, layers, positions, bank, args, ids):
    # Store only source vectors, on CPU; reuse across all epochs and methods.
    cache = {}
    for batch in batches(bank, args.batch_size):
        inputs, pos, last = encode_batch(tokenizer, [p['source'] for p in batch], positions, device)
        storage, hooks = {}, []
        try:
            for layer in layers:
                hooks.append(blocks[layer].register_forward_hook(cache_hook(storage, layer, pos)))
            predict(model, inputs, last, ids)
        finally:
            for h in hooks:
                h.remove()
        for (layer, position), tensor in storage.items():
            key = (layer, position)
            if key not in cache:
                cache[key] = {}
            for p, vec in zip(batch, tensor.cpu()):
                cache[key][p['pair_id']] = vec.clone()
    return cache


def forward_patched(model, tokenizer, device, block, handle, bank_batch, source_cache, position, ids):
    inputs, positions, last = encode_batch(tokenizer, [p['base'] for p in bank_batch], [position], device)
    donor = torch.stack([source_cache[p['pair_id']] for p in bank_batch]).to(device)
    hook = block.register_forward_hook(train_hook(handle, donor, positions[position]))
    try:
        logits = model(**inputs, use_cache=False).logits
        rows = torch.arange(logits.shape[0], device=logits.device)
        logits = logits[rows, last.to(logits.device)].float()
    finally:
        hook.remove()
    target = torch.tensor([LETTERS.index(p['y_cf']) for p in bank_batch], device=logits.device)
    choice_ids = torch.tensor(ids, device=logits.device)
    choices = logits.index_select(-1, choice_ids)
    return logits, choices, target, choice_ids


@torch.no_grad()
def evaluate(model, tokenizer, device, block, handle, bank, source_cache, position, ids, args, writer=None, layer=None):
    handle.eval()
    n = cf = raw_cf = base = other = 0
    for batch in batches(bank, args.batch_size):
        logits, choices, target, choice_ids = forward_patched(model, tokenizer, device, block, handle, batch, source_cache, position, ids)
        preds = choices.argmax(-1).cpu().tolist()
        raw = logits.argmax(-1).cpu().tolist()
        scores = choices.cpu().tolist()
        for i, p in enumerate(batch):
            y_pred = LETTERS[preds[i]]
            y_cf, y_base = p['y_cf'], p['base']['Y']
            hit, retained = y_pred == y_cf, y_pred == y_base
            raw_hit = raw[i] == ids[LETTERS.index(y_cf)]
            n += 1
            cf += hit
            raw_cf += raw_hit
            base += retained
            other += not (hit or retained)
            if writer is not None:
                row = dict(pair_id=p['pair_id'], position=position, layer=layer,
                           base_FP=p['base']['FP'], source_FP=p['source']['FP'],
                           Y_base=y_base, Y_source=p['source']['Y'], Y_cf=y_cf, Y_pred=y_pred,
                           raw_token_id=raw[i], raw_is_cf=int(raw_hit), is_cf=int(hit))
                row.update({f'logit_{letter}': score for letter, score in zip(LETTERS, scores[i])})
                writer.writerow(row)
    assert n == len(bank) and cf + base + other == n
    return dict(n=n, iia=cf/n, raw_iia=raw_cf/n, base_retention=base/n, other_rate=other/n,
                n_cf=cf, n_base=base, n_other=other)


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(args.seed)
    output = Path(args.output)
    check_output(output)
    banks, dataset_meta = load_dataset(args.dataset, args.model, args.dtype)
    stats = dataset_meta["clean"]
    n_excluded = dataset_meta["excluded_groups"]
    device = torch.device(args.device)
    dtype = {'bfloat16': torch.bfloat16, 'float16': torch.float16, 'float32': torch.float32}[args.dtype]
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    tokenizer.padding_side = 'right'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    model.requires_grad_(False)
    blocks = model.model.layers
    layers = args.layers if args.layers is not None else list(range(len(blocks)))
    positions = args.positions
    assert layers and len(set(layers)) == len(layers) and all(0 <= l < len(blocks) for l in layers)
    assert len(set(positions)) == len(positions)
    assert 0 < args.dim <= model.config.hidden_size
    assert min(args.epochs, args.batch_size) > 0
    ids = answer_ids(tokenizer, banks['train'][0]['base']['prompt'])
    if dict(zip(LETTERS, ids)) != dataset_meta['answer_ids']:
        raise ValueError('Answer token IDs differ from dataset')
    check_output(output)
    output.mkdir(parents=True, exist_ok=True)
    for split, bank in banks.items():
        save_jsonl(output / f'{split}_pairs.jsonl', bank)
    save_jsonl(output / 'pairs.jsonl', banks['test'])  # analyzer compatibility
    meta = dict(vars(args), layers=layers, clean=stats, excluded_groups=n_excluded,
                answer_ids=dict(zip(LETTERS, ids)), dataset_sha256=dataset_meta['sha256'], hook='decoder_block_output',
                projection='h_b + ((h_s-h_b) @ Q) @ Q.T', split_group='sorted object-color mapping, sorted options')
    (output / 'metadata.json').write_text(json.dumps(meta, indent=2))
    # Cache only one position at a time to bound host RAM.
    summary, history = [], []
    fields = ['pair_id', 'position', 'layer', 'base_FP', 'source_FP', 'Y_base', 'Y_source',
              'Y_cf', 'Y_pred', 'raw_token_id', 'raw_is_cf', 'is_cf', *[f'logit_{x}' for x in LETTERS]]
    with (output / 'predictions.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for position in positions:
            caches = {}
            for split, bank in banks.items():
                caches[split] = cache_bank(model, tokenizer, device, blocks, layers, [position], bank, args, ids)
            for layer in layers:
                print(f'Training FP | {position} | L{layer}', flush=True)
                torch.manual_seed(args.seed)
                handle = FPSubspace(model.config.hidden_size, args.dim).to(device)
                optimizer = torch.optim.Adam(handle.parameters(), lr=args.lr)
                best_state, best_cal, best_epoch = None, None, None
                for epoch in range(1, args.epochs + 1):
                    handle.train()
                    train = banks['train'].copy()
                    random.Random(args.seed + epoch).shuffle(train)
                    total, n = 0., 0
                    for batch in batches(train, args.batch_size):
                        optimizer.zero_grad(set_to_none=True)
                        logits, choices, target, choice_ids = forward_patched(model, tokenizer, device, blocks[layer], handle, batch, caches['train'][(layer, position)], position, ids)
                        if args.loss == 'full_vocab':
                            loss = F.cross_entropy(logits, choice_ids[target])
                        else:
                            loss = F.cross_entropy(choices, target)
                        if not torch.isfinite(loss):
                            raise RuntimeError(f'Nonfinite loss L{layer}, epoch {epoch}')
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(handle.parameters(), 1.)
                        optimizer.step()
                        total += loss.item() * len(batch)
                        n += len(batch)
                    cal = evaluate(model, tokenizer, device, blocks[layer], handle, banks['cal'], caches['cal'][(layer, position)], position, ids, args)
                    row = dict(position=position, layer=layer, epoch=epoch, train_loss=total/n, cal_iia=cal['iia'], cal_raw_iia=cal['raw_iia'])
                    history.append(row)
                    print(row, flush=True)
                    # Cal only; keep earliest epoch in ties.
                    if best_cal is None or cal['iia'] > best_cal['iia']:
                        best_cal, best_epoch = cal, epoch
                        best_state = {k: v.detach().cpu().clone() for k, v in handle.state_dict().items()}
                handle.load_state_dict(best_state)
                checkpoint = output / f'FP_{position}_L{layer}.pt'
                with torch.no_grad():
                    basis = handle.basis().cpu()
                torch.save(dict(state_dict=best_state, basis=basis, position=position, layer=layer,
                                dim=args.dim, best_epoch=best_epoch, cal_iia=best_cal['iia'],
                                seed=args.seed, model=args.model), checkpoint)
                test = evaluate(model, tokenizer, device, blocks[layer], handle, banks['test'], caches['test'][(layer, position)], position, ids, args, writer, layer)
                f.flush()
                row = dict(variable='FP', position=position, layer=layer, seed=args.seed,
                           best_epoch=best_epoch, cal_iia=best_cal['iia'], cal_raw_iia=best_cal['raw_iia'], **test)
                summary.append(row)
                write_csv(output / 'sdas_iia.csv', summary)
                write_csv(output / 'training_history.csv', history)
                print('Completed:', row, flush=True)
                del handle, optimizer
            del caches
    # Reuse plotting helper with test IIA but do not call it full-vector.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metric in ('cal_iia', 'iia'):
        values = {(r['position'], r['layer']): r[metric] for r in summary}
        fig, ax = plt.subplots(figsize=(max(7, .6*len(layers)), 2+len(positions)*.65))
        matrix = [[values[p, l] for l in layers] for p in positions]
        im = ax.imshow(matrix, aspect='auto', vmin=0, vmax=1, cmap='viridis')
        ax.set_xticks(range(len(layers)), layers)
        ax.set_yticks(range(len(positions)), positions)
        ax.set_xlabel('Decoder block index (resid_post)')
        ax.set_title('FP SDAS | ' + ('Calibration IIA' if metric == 'cal_iia' else 'Test IIA'))
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                ax.text(j, i, f'{value:.2f}', ha='center', va='center', color='white' if value < .55 else 'black')
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(output / f'{metric}_heatmap.png', dpi=180)
        plt.close(fig)
    print('Results:', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='meta-llama/Llama-3.1-8B')
    parser.add_argument('--layers', type=int, nargs='+', default=list(range(5, 13)))
    parser.add_argument('--positions', nargs='+', choices=['question_object', 'question_mark', 'last_token'], default=['question_object'])
    parser.add_argument('--dim', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=.01)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dtype', choices=['bfloat16','float16','float32'], default='bfloat16')
    parser.add_argument('--loss', choices=['full_vocab', 'choices'], default='full_vocab')
    parser.add_argument('--dataset', required=True, help='Folder generated by diverse_objects_fp_dataset.py')
    parser.add_argument('--output', default='results_fp_diverse_sdas_seed0')
    run(parser.parse_args())
