#!/usr/bin/env python3
"""Four-object MCQA: fixed FP template, controlled/sensitive/invariance banks.
O_i_swap patches two slots for controlled/sensitive, one for invariance.
Q controlled swaps two full statements, fixing query, mapping, options and labels.
Q is exact query-to-context-object last-subtoken distance (positive, token units).
"""
import argparse
import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path

LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
OBJECTS = ('ball', 'car', 'cup', 'book', 'chair', 'table', 'bag', 'hat',
           'shoe', 'bottle', 'plate', 'box')
COLORS = ('red', 'blue', 'green', 'yellow', 'black', 'white', 'purple', 'orange')
OBJECT_VARS = tuple(f'O{i}_swap' for i in range(1, 5))
VARS = (*OBJECT_VARS, 'Q', 'AP', 'AT')
BANKS = (('train', 'controlled'), ('cal', 'controlled'), ('test', 'controlled'),
         ('test', 'sensitive'), ('test', 'invariance'),
         ('cal', 'diagnostic'), ('test', 'diagnostic'))
SCHEMA = 'mcqa_relative_v4'


def bank_vars(mode):
    if mode == 'diagnostic':
        return ('Q', 'AP')
    return VARS


def swap(xs, i, j):
    xs = list(xs)
    xs[i], xs[j] = xs[j], xs[i]
    return xs


def render(scene):
    text, spans = '', {}
    for i, (obj, color) in enumerate(zip(scene['objects'], scene['colors']), 1):
        if i > 1:
            text += '\n'
        text += 'The '
        spans[f'O{i}'] = [len(text), len(text) + len(obj)]
        text += obj + ' is '
        spans[f'C{i}'] = [len(text), len(text) + len(color)]
        text += color + '.'
    text += '\n\nWhich color is the '
    spans['Q'] = [len(text), len(text) + len(scene['query'])]
    text += scene['query'] + '?\n\n'
    for i, (letter, color) in enumerate(zip(scene['labels'], scene['options'])):
        text += letter + '. '
        spans[f'AP{i}'] = [len(text), len(text) + len(color)]
        text += color + '\n'
    text += '\nAnswer:'
    return text, spans


def scene(rng, group):
    return dict(objects=rng.sample(OBJECTS, 4), colors=rng.sample(group, 4),
                query=None, options=rng.sample(group, 4), labels=rng.sample(list(LETTERS), 4))


def values(s, layout, overrides=None):
    """Structural equations. Colors by context SLOT, query, options and labels are exogenous.
    O interventions must leave a unique queried object. Q overrides must map to a base slot.
    AP is zero-based; Q is token distance; AT/Y are answer letters.
    """
    d = overrides or {}
    obj = [d.get(f'O{i+1}', x) for i, x in enumerate(s['objects'])]
    if len(set(obj)) != 4 or s['query'] not in obj:
        raise ValueError('Invalid object assignment: unique queried object required')
    q = d.get('Q', layout[obj.index(s['query'])])
    if q not in layout:
        raise ValueError('Q does not point to a base object token')
    color = s['colors'][layout.index(q)]
    ap = d.get('AP', s['options'].index(color))
    at = d.get('AT', s['labels'][ap])
    return {**{f'O{i+1}': x for i, x in enumerate(obj)}, 'Q': q, 'AP': ap, 'AT': at, 'Y': at}


def force_ap(s, ap):
    chosen = s['colors'][s['objects'].index(s['query'])]
    s['options'] = swap(s['options'], s['options'].index(chosen), ap)


def force_at(s, ap, at):
    if at in s['labels']:
        s['labels'] = swap(s['labels'], s['labels'].index(at), ap)
    else:
        s['labels'][ap] = at


def different(rng, xs, x):
    return rng.choice([v for v in xs if v != x])


def clone(s):
    return {k: list(v) if isinstance(v, list) else v for k, v in s.items()}


def random_source(rng, group, base, objects=None):
    # Independent nuisance assignments, conditional on the pair's object/color sets.
    s = scene(rng, group)
    s['objects'] = rng.sample(base['objects'], 4) if objects is None else list(objects)
    s['query'] = rng.choice(s['objects'])
    return s


def candidate(rng, group, var, mode, layout, q_style="row_swap"):
    b = scene(rng, group)
    anchor = int(var[1]) - 1 if var in OBJECT_VARS else None
    slots = []
    if anchor is not None:
        slots = [anchor]
        if mode != 'invariance':
            slots.append(different(rng, list(range(4)), anchor))
    qslot = rng.choice(slots) if anchor is not None and mode == 'controlled' else rng.randrange(4)
    b['query'] = b['objects'][qslot]
    bv = values(b, layout)

    if mode == 'controlled' and var == 'Q' and q_style == 'row_swap':
        s = clone(b)
        j = different(rng, list(range(4)), qslot)
        s['objects'] = swap(b['objects'], qslot, j)
        s['colors'] = swap(b['colors'], qslot, j)
        # Same query, object-color mapping, options, labels and clean answer.
    elif mode == 'controlled' or (mode == 'diagnostic' and var == 'AP'):
        # Resample nuisance colors/options/labels independently; condition only
        # on the structural equalities and targeted counterfactual.
        objects = swap(b['objects'], *slots) if anchor is not None else b['objects']
        s = random_source(rng, group, b, objects)
        new_slot = different(rng, list(range(4)), qslot) if var == 'Q' else qslot
        s['query'] = s['objects'][new_slot]
        ap = different(rng, list(range(4)), bv['AP']) if var == 'AP' else bv['AP']
        force_ap(s, ap)
        at = different(rng, list(LETTERS), bv['AT']) if var == 'AT' else bv['AT']
        force_at(s, ap, at)
    elif mode == 'diagnostic':
        assert var == 'Q'
        s = random_source(rng, group, b)
    elif mode in ('sensitive', 'invariance'):
        if anchor is not None:
            # Joint intervention must remain a valid permutation of base identities.
            # The nonpatched slots may change or remain unchanged independently.
            objects = list(b['objects'])
            if mode == 'sensitive':
                objects = swap(objects, *slots)
            remaining = [i for i in range(4) if i not in slots]
            shuffled = rng.sample([objects[i] for i in remaining], len(remaining))
            for i, obj in zip(remaining, shuffled):
                objects[i] = obj
            s = random_source(rng, group, b, objects)
        else:
            s = random_source(rng, group, b)
            if mode == 'invariance':
                if var == 'Q':
                    s['query'] = s['objects'][qslot]
                elif var == 'AP':
                    force_ap(s, bv['AP'])
                elif var == 'AT':
                    force_at(s, values(s, layout)['AP'], bv['AT'])
                else:
                    raise ValueError(var)
    else:
        raise ValueError(mode)

    # Exclude self-pairs, not pairs whose non-target variables happen to agree.
    if b == s:
        return None
    sv = values(s, layout)
    intervention = [f'O{i+1}' for i in slots] if anchor is not None else [var]
    changed = [v for v in bv if v != 'Y' and bv[v] != sv[v]]
    target = values(b, layout, {v: sv[v] for v in intervention})
    if mode == 'controlled' and var == 'Q' and q_style == 'row_swap':
        assert bv['Q'] != sv['Q'] and target['Y'] != bv['Y']
    elif mode == 'controlled':
        if set(changed) != set(intervention) or target['Y'] == bv['Y']:
            return None
    elif mode == 'sensitive':
        # Only the intervened target must differ. No downstream or Y filter.
        if not set(intervention) <= set(changed):
            return None
    elif mode == 'diagnostic':
        if var == 'Q' and bv['Q'] == sv['Q']:
            return None
    else:
        # Only the intervened target must agree. No non-target or source Y filter.
        if set(intervention) & set(changed):
            return None
        assert target['Y'] == bv['Y']
    identity_color = b['colors'][b['objects'].index(s['query'])]
    color = s['colors'][s['objects'].index(s['query'])]
    y_identity = b['labels'][b['options'].index(identity_color)]
    y_color = b['labels'][b['options'].index(color)]
    if mode == 'diagnostic' and var == 'Q' and len({target['Y'], y_identity, y_color, bv['Y']}) != 4:
        return None
    # AP shortcut: find the base chosen color in the SOURCE option ordering.
    base_color = b['colors'][qslot]
    shortcut_slot = s['options'].index(base_color)
    if mode == 'diagnostic' and var == 'AP':
        if len({target['Y'], b['labels'][shortcut_slot], bv['Y']}) != 3:
            return None
    return dict(base=b, source=s, variable=var, mode=mode, intervention=intervention,
                **({'q_style': q_style} if var == 'Q' and mode == 'controlled' else {}),
                base_values=bv, source_values=sv, targets=target, y_cf=target['Y'],
                y_identity=y_identity, y_color=y_color,
                y_option_content=b['labels'][shortcut_slot],
                y_option_content_source_label=s['labels'][shortcut_slot], changed=changed)


def token_positions(tokenizer, s):
    prompt, spans = render(s)
    tok = tokenizer(prompt, add_special_tokens=True, return_offsets_mapping=True)
    positions = {}
    for name, (a, b) in spans.items():
        hits = [i for i, (lo, hi) in enumerate(tok['offset_mapping'])
                if hi > lo and lo < b and hi > a]
        if not hits:
            raise ValueError(f'No token for {name}: {prompt!r}')
        positions[name] = hits[-1]
    positions['AT'] = len(tok['input_ids']) - 1
    layout = [positions['Q'] - positions[f'O{i}'] for i in range(1, 5)]
    return dict(prompt=prompt, ids=tok['input_ids'], positions=positions, layout=layout)


def answer_ids(tokenizer, ex):
    ids = []
    for letter in LETTERS:
        full = tokenizer(ex['prompt'] + ' ' + letter, add_special_tokens=True)['input_ids']
        if full[:-1] != ex['ids']:
            raise ValueError(f'Answer {letter} is not one appended token')
        ids.append(full[-1])
    assert len(set(ids)) == len(LETTERS)
    return ids


def bank_path(folder, split, mode, var):
    return Path(folder) / split / mode / f'{var}.jsonl'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_groups(seed):
    # Same complete color-combination pool for all splits.
    groups = list(itertools.combinations(COLORS, 4))
    return {split: list(groups) for split in ('train', 'cal', 'test')}


def prompt_split(prompt, split_seed):
    # Fix membership before sampling, based ONLY on the full rendered prompt.
    # The partition is implicit: no need to enumerate the entire prompt space.
    digest = hashlib.sha256(f'{split_seed}\0{prompt}'.encode('utf-8')).digest()
    bucket = int.from_bytes(digest[:8], 'big') % 4
    return ('train', 'train', 'cal', 'test')[bucket]


def pair_in_split(pair, split, split_seed):
    for side in ('base', 'source'):
        if prompt_split(render(pair[side])[0], split_seed) != split:
            return False
    return True


def q_transition(pair, layout):
    """Directed transition in zero-based object positions, not token distances."""
    i = layout.index(pair['base_values']['Q'])
    j = layout.index(pair['source_values']['Q'])
    assert i != j
    return f'{i}->{j}'


def q_transition_quota(n, split_seed):
    transitions = [f'{i}->{j}' for i in range(4) for j in range(4) if i != j]
    # Same ordering for all splits, so equal-sized cal/test have identical quotas.
    random.Random(split_seed).shuffle(transitions)
    count, remainder = divmod(n, len(transitions))
    return {t: count + int(i < remainder) for i, t in enumerate(transitions)}


def validate(p, layout, var, mode):
    assert p['variable'] == var and p['mode'] == mode
    b, s = p['base'], p['source']
    assert set(b['objects']) == set(s['objects']) and len(set(b['objects'])) == 4
    assert set(b['colors']) == set(s['colors']) == set(b['options']) == set(s['options'])
    for x in (b, s):
        assert len(x['labels']) == len(set(x['labels'])) == 4
        assert set(x['labels']) <= set(LETTERS)
    bv, sv = values(b, layout), values(s, layout)
    assert p['base_values'] == bv and p['source_values'] == sv
    iv = p['intervention']
    assert p['targets'] == values(b, layout, {v: sv[v] for v in iv})
    assert p['y_cf'] == p['targets']['Y']
    changed = [v for v in bv if v != 'Y' and bv[v] != sv[v]]
    assert changed == p['changed']
    if var in OBJECT_VARS:
        assert var.split('_')[0] in iv and all(v.startswith('O') for v in iv)
        assert len(iv) == (1 if mode == 'invariance' else 2)
    else:
        assert iv == [var]
    if mode == 'controlled' and var == 'Q':
        style = p.get('q_style', 'row_swap')
        assert style in ('row_swap', 'strict_controlled')
        assert bv['Q'] != sv['Q']
        assert bv['AP'] == sv['AP'] and bv['AT'] == sv['AT']
        assert p['y_cf'] != bv['Y']
        if style == 'strict_controlled':
            assert b['objects'] == s['objects'] and b['query'] != s['query']
            assert set(changed) == {'Q'}
            assert p['y_identity'] == p['y_cf']
        else:
            i = b['objects'].index(b['query'])
            j = s['objects'].index(s['query'])
            assert s['objects'] == swap(b['objects'], i, j)
            assert s['colors'] == swap(b['colors'], i, j)
            assert set(changed) == {f'O{i+1}', f'O{j+1}', 'Q'}
            assert b['query'] == s['query'] and b['options'] == s['options'] and b['labels'] == s['labels']
            assert dict(zip(b['objects'], b['colors'])) == dict(zip(s['objects'], s['colors']))
            assert p['y_identity'] == p['y_color'] == bv['Y']
    elif mode == 'controlled':
        assert set(changed) == set(iv) and p['y_cf'] != bv['Y']
    elif mode == 'sensitive':
        assert set(iv) <= set(changed)
    elif mode == 'diagnostic':
        if var == 'Q':
            assert bv['Q'] != sv['Q']
            assert len({p['y_cf'], p['y_identity'], p['y_color'], bv['Y']}) == 4
        else:
            assert var == 'AP' and set(changed) == {'AP'}
            assert len({p['y_cf'], p['y_option_content'], bv['Y']}) == 3
    else:
        assert not set(iv) & set(changed) and p['y_cf'] == bv['Y']
    assert b != s
    base_color = b['colors'][b['objects'].index(b['query'])]
    slot = s['options'].index(base_color)
    assert p['y_option_content'] == b['labels'][slot]
    assert p['y_option_content_source_label'] == s['labels'][slot]
    assert p['y_identity'] == b['labels'][b['options'].index(b['colors'][b['objects'].index(s['query'])])]
    assert p['y_color'] == b['labels'][b['options'].index(s['colors'][s['objects'].index(s['query'])])]
    if var in OBJECT_VARS and len(iv) == 2 and mode != 'invariance':
        assert bv[iv[0]] == sv[iv[1]] and bv[iv[1]] == sv[iv[0]]


def read_bank(folder, meta, split, mode, var):
    path = bank_path(folder, split, mode, var)
    key = str(path.relative_to(folder))
    if meta['schema'] != SCHEMA:
        raise ValueError(f'Expected {SCHEMA}; regenerate the dataset')
    info = meta['banks'][key]
    if sha(path) != info['sha256']:
        raise ValueError(f'Bank hash mismatch: {path}')
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert len(rows) == info['n'] and len({p['pair_id'] for p in rows}) == len(rows)
    for p in rows:
        validate(p, meta['layout'], var, mode)
        assert meta['split_policy'] == 'full_prompt_sha256_v1'
        assert pair_in_split(p, split, meta['split_seed']), (key, p['pair_id'])
    if var == 'Q' and mode == 'controlled' and 'q_transition_quota' in info:
        quota = q_transition_quota(len(rows), meta['split_seed'])
        actual = Counter(q_transition(p, meta['layout']) for p in rows)
        assert info['q_transition_quota'] == quota
        assert info['q_transition_counts'] == {t: actual[t] for t in quota}
        assert all(actual[t] == quota[t] for t in quota), (key, actual, quota)
    if var == 'Q' and mode == 'controlled':
        styles = Counter(p.get('q_style', 'row_swap') for p in rows)
        if 'q_style_counts' in info:
            assert split == 'train' and dict(styles) == info['q_style_counts']
            assert styles['strict_controlled'] in (len(rows) // 2, len(rows))
            assert styles['row_swap'] + styles['strict_controlled'] == len(rows)
            for style, counts in info['q_style_transition_counts'].items():
                actual = Counter(q_transition(p, meta['layout']) for p in rows
                                 if p.get('q_style', 'row_swap') == style)
                assert counts == {t: actual[t] for t in counts}
        else:
            assert styles == {'row_swap': len(rows)}
    return rows


def collate(examples, pad, device):
    import torch
    width = max(len(x['ids']) for x in examples)
    ids = [x['ids'] + [pad] * (width - len(x['ids'])) for x in examples]
    mask = [[1] * len(x['ids']) + [0] * (width - len(x['ids'])) for x in examples]
    return (torch.tensor(ids, device=device), torch.tensor(mask, device=device),
            torch.tensor([len(x['ids']) - 1 for x in examples], device=device))


def final_logits(model, examples, pad, device):
    import torch
    ids, mask, last = collate(examples, pad, device)
    out = model.model(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True)
    return model.lm_head(out.last_hidden_state[torch.arange(len(examples), device=device), last]).float()


def generate(args):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    folder = Path(args.output)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f'Nonempty output: {folder}')
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if not tok.is_fast:
        raise ValueError('Fast tokenizer required')
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    rng = random.Random(args.seed)
    groups = split_groups(args.split_seed)
    # Pick the modal tokenizer layout, not an accidental rare multi-token word.
    probe = []
    for _ in range(128):
        first = scene(rng, rng.choice(groups['train']))
        first['query'] = rng.choice(first['objects'])
        probe.append(token_positions(tok, first))
    layout_counts = Counter(tuple(x['layout']) for x in probe)
    layout = list(layout_counts.most_common(1)[0][0])
    ex = next(x for x in probe if x['layout'] == layout)
    ids = answer_ids(tok, ex)
    print('Modal Q distance layout:', layout, '| probe count:', layout_counts[tuple(layout)], '/128', flush=True)
    assert sorted(layout, reverse=True) == layout and len(set(layout)) == 4
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype)).to(args.device).eval()
    model.requires_grad_(False)
    folder.mkdir(parents=True, exist_ok=True)
    sizes = {'train': args.n_train, 'cal': args.n_cal, 'test': args.n_test}
    meta = dict(schema=SCHEMA, model=args.model, dtype=args.dtype, seed=args.seed,
                split_seed=args.split_seed, layout=layout, answer_ids=ids, strict_clean=args.strict_clean,
                split_policy='full_prompt_sha256_v1',
                split_fractions={'train': 0.5, 'cal': 0.25, 'test': 0.25},
                split_groups=groups, banks={})
    all_seen = set()
    for split, mode in BANKS:
        for var in bank_vars(mode):
            bank, stats = [], Counter()
            seen = set()
            target_n = sizes[split]
            quota = q_transition_quota(target_n, args.split_seed) if var == 'Q' and mode == 'controlled' else None
            transition_counts = Counter()
            attempts = 0
            while len(bank) < target_n and attempts < args.max_candidates:
                proposals, encoded = [], []
                for _ in range(args.batch_size):
                    attempts += 1
                    p = candidate(rng, rng.choice(groups[split]), var, mode, layout)
                    if p is None:
                        continue
                    if not pair_in_split(p, split, args.split_seed):
                        stats['split_rejected'] += 1
                        continue
                    validate(p, layout, var, mode)
                    if quota is not None:
                        transition = q_transition(p, layout)
                        if transition_counts[transition] >= quota[transition]:
                            stats['quota_rejected'] += 1
                            continue
                    b, s = token_positions(tok, p['base']), token_positions(tok, p['source'])
                    if b['layout'] != layout or s['layout'] != layout:
                        stats['layout_rejected'] += 1
                        continue
                    if answer_ids(tok, b) != ids or answer_ids(tok, s) != ids:
                        raise ValueError('Inconsistent answer token IDs')
                    key = tuple(sorted([b['prompt'], s['prompt']]))
                    if key in seen or key in all_seen:
                        continue
                    seen.add(key)
                    proposals.append((p, key)); encoded.extend([b, s])
                if not proposals:
                    continue
                with torch.no_grad():
                    logits = final_logits(model, encoded, tok.pad_token_id, args.device)
                    preds = logits[:, ids].argmax(-1).cpu().tolist()
                    raw = logits.argmax(-1).cpu().tolist()
                for i, (p, key) in enumerate(proposals):
                    stats['evaluated'] += 1
                    bpred, spred = LETTERS[preds[2*i]], LETTERS[preds[2*i+1]]
                    okb = bpred == p['base_values']['Y']; oks = spred == p['source_values']['Y']
                    if args.strict_clean:
                        okb &= raw[2*i] == ids[LETTERS.index(p['base_values']['Y'])]
                        oks &= raw[2*i+1] == ids[LETTERS.index(p['source_values']['Y'])]
                    stats['clean_base'] += okb; stats['clean_source'] += oks
                    stats['clean_both'] += okb and oks
                    if not (okb and oks) or len(bank) == target_n:
                        continue
                    # Count only accepted pairs AFTER clean filtering. Recheck because
                    # multiple proposals in the same batch may fill the last quota.
                    if quota is not None:
                        transition = q_transition(p, layout)
                        if transition_counts[transition] >= quota[transition]:
                            stats['quota_rejected'] += 1
                            continue
                        transition_counts[transition] += 1
                    p['pair_id'] = f'{split}/{mode}/{var}/{len(bank)}'
                    p['base_pred'], p['source_pred'] = bpred, spred
                    bank.append(p); all_seen.add(key)
            if len(bank) != target_n:
                missing = {} if quota is None else {t: quota[t] - transition_counts[t] for t in quota if transition_counts[t] < quota[t]}
                raise RuntimeError(f'Insufficient pairs {split}/{mode}/{var}: {len(bank)}/{target_n}; {stats}; missing transitions: {missing}')
            if quota is not None:
                assert all(transition_counts[t] == quota[t] for t in quota)
            path = bank_path(folder, split, mode, var)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('w') as f:
                for p in bank:
                    f.write(json.dumps(p) + '\n')
            output_changes = sum(p['y_cf'] != p['base_values']['Y'] for p in bank)
            change_counts = Counter(v for p in bank for v in p['changed'])
            meta['banks'][str(path.relative_to(folder))] = dict(
                n=len(bank), sha256=sha(path), clean=dict(stats), attempts=attempts,
                cf_changed_n=output_changes, cf_unchanged_n=len(bank)-output_changes,
                variable_change_counts=dict(change_counts),
                label_overlap_hist=dict(Counter(len(set(p['base']['labels']) & set(p['source']['labels'])) for p in bank)),
                identity_shortcut_agreement=sum(p['y_identity']==p['y_cf'] for p in bank)/len(bank),
                color_shortcut_agreement=sum(p['y_color']==p['y_cf'] for p in bank)/len(bank),
                option_content_shortcut_agreement=sum(p['y_option_content']==p['y_cf'] for p in bank)/len(bank))
            if quota is not None:
                info = meta['banks'][str(path.relative_to(folder))]
                info['q_transition_quota'] = quota
                info['q_transition_counts'] = {t: transition_counts[t] for t in quota}
                print(f'{split}/{mode}/{var} Q transitions: {info["q_transition_counts"]}', flush=True)
            print(f'{split}/{mode}/{var}: {len(bank)} | {dict(stats)}', flush=True)
    (folder / 'metadata.json').write_text(json.dumps(meta, indent=2))
    prompts = {split: set() for split in sizes}
    for split, mode in BANKS:
        for var in bank_vars(mode):
            for pair in read_bank(folder, meta, split, mode, var):
                for side in ('base', 'source'):
                    prompts[split].add(render(pair[side])[0])
    for a, b in itertools.combinations(prompts, 2):
        overlap = prompts[a] & prompts[b]
        assert not overlap, (a, b, len(overlap))
        print(f'Prompt overlap {a}/{b}: {len(overlap)}', flush=True)
    if sizes['cal'] == sizes['test']:
        cal_key = 'cal/controlled/Q.jsonl'
        test_key = 'test/controlled/Q.jsonl'
        assert meta['banks'][cal_key]['q_transition_counts'] == meta['banks'][test_key]['q_transition_counts']
        print('Q controlled cal/test transition histograms match exactly', flush=True)
    print('Unique prompts:', {split: len(pool) for split, pool in prompts.items()}, flush=True)
    print('Saved', folder, '| exact Q distances:', layout, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', default='data_relative_4objects_v4_seed0')
    p.add_argument('--model', default='meta-llama/Llama-3.1-8B')
    p.add_argument('--dtype', choices=['bfloat16', 'float16', 'float32'], default='bfloat16')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--split-seed', type=int, default=0)
    p.add_argument('--n-train', type=int, default=800)
    p.add_argument('--n-cal', type=int, default=400)
    p.add_argument('--n-test', type=int, default=400)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--max-candidates', type=int, default=100000)
    p.add_argument('--strict-clean', action='store_true')
    args = p.parse_args()
    assert min(args.n_train, args.n_cal, args.n_test, args.batch_size) > 0
    generate(args)


if __name__ == '__main__':
    main()
