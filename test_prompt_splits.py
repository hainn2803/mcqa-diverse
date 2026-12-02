"""Test actual bank sizes and pair constraints before Llama clean filtering."""
import itertools
import random
from mcqa_relative_dataset import BANKS, bank_vars, split_groups, candidate, validate, pair_in_split, render, OBJECT_VARS


def main():
    rng = random.Random(0)
    groups = split_groups(0)
    assert groups['train'] == groups['cal'] == groups['test']
    sizes = {'train': 800, 'cal': 400, 'test': 400}
    prompts = {s: set() for s in sizes}
    colors = {s: set() for s in sizes}
    seen = set()
    total = 0
    layout = [23, 18, 13, 8]
    for split, mode in BANKS:
        for var in bank_vars(mode):
            n = 0
            while n < sizes[split]:
                p = candidate(rng, rng.choice(groups[split]), var, mode, layout)
                if p is None or not pair_in_split(p, split, 0):
                    continue
                validate(p, layout, var, mode)
                key = tuple(sorted(render(p[side])[0] for side in ('base', 'source')))
                if key in seen:
                    continue
                seen.add(key)
                prompts[split].update(key)
                for side in ('base', 'source'):
                    colors[split].add(tuple(sorted(p[side]['colors'])))
                if var == 'Q' and mode == 'controlled':
                    assert p['y_cf'] != p['y_identity'] == p['y_color'] == p['base_values']['Y']
                    assert p['intervention'] == ['Q']
                if var in OBJECT_VARS and mode == 'invariance':
                    assert p['intervention'] == [var.split('_')[0]]
                n += 1
            total += n
    for a, b in itertools.combinations(prompts, 2):
        assert not prompts[a] & prompts[b]
        print(a, b, 'overlap:', len(prompts[a] & prompts[b]))
    assert all(len(x) == 70 for x in colors.values())
    print('Color combination coverage:', {s: len(x) for s, x in colors.items()})
    print('Validated', total, 'pairs before model clean filtering')


if __name__ == '__main__':
    main()
