"""Two-object MCQA SCM and reproducible contrastive banks (no GPU dependency)."""
from dataclasses import dataclass, asdict, replace
import itertools
import random
import string
import argparse
import json
from pathlib import Path
from functools import lru_cache

COLORS = ('red','blue','green','yellow','black','white','pink','purple','orange','brown','gray','gold')
OBJECTS = (
    'ball', 'car', 'book', 'chair', 'table', 'bottle', 'bag', 'cup', 'pen', 'box',
    'hat', 'shoe', 'phone', 'clock', 'vase', 'bike', 'shirt', 'umbrella', 'plate', 'bowl',
)
OBJECT_PAIRS = tuple(itertools.combinations(OBJECTS, 2))
LETTERS = string.ascii_uppercase
VARS = ('C1','C2','C_chosen','AP','AT')
ORDER = tuple(reversed(VARS))
DESC = {'C1': ('C_chosen','AP','AT'), 'C2': ('C_chosen','AP','AT'),
        'C_chosen': ('AP','AT'), 'AP': ('AT',), 'AT': ()}
CLASSES = {'C1':len(COLORS),'C2':len(COLORS),'C_chosen':len(COLORS),'AP':4,'AT':26}

@dataclass(frozen=True)
class Scene:
    object_1: str
    object_2: str
    color_1: str
    color_2: str
    query: str
    options: tuple
    labels: tuple
    reverse: bool

    def __post_init__(self):
        assert self.object_1 != self.object_2
        assert self.object_1 in OBJECTS and self.object_2 in OBJECTS
        assert self.query in (self.object_1, self.object_2)
        assert len(self.options)==len(set(self.options))==len(self.labels)==len(set(self.labels))==4
        assert self.color_1 in self.options and self.color_2 in self.options

    def render(self):
        text = ''
        spans = {}
        facts = [(self.object_1, self.color_1, 'C1'), (self.object_2, self.color_2, 'C2')]
        if self.reverse:
            facts.reverse()
        for obj, color, var in facts:
            if text:
                text += ' '
            text += f'The {obj} is '
            spans[var] = [(len(text),len(text)+len(color))]
            text += color + '.'
        text += f'\n\nQuestion: What color is the {self.query}'
        spans['C_chosen'] = [(len(text),len(text)+1)]
        text += '?\n'
        spans['AP'] = []
        for letter,color in zip(self.labels,self.options):
            text += f'({letter}) '
            spans['AP'].append((len(text),len(text)+len(color)))
            text += color+'\n'
        text += 'The correct answer is ('
        spans['AT'] = [(len(text)-1,len(text))]
        return text, spans


def scm(scene, overrides=None):
    """Surgical interventions; the query selector and options belong to BASE."""
    o = overrides or {}
    c1 = o.get('C1', COLORS.index(scene.color_1))
    c2 = o.get('C2', COLORS.index(scene.color_2))
    chosen = o.get('C_chosen', c1 if scene.query == scene.object_1 else c2)
    ap = o['AP'] if 'AP' in o else scene.options.index(COLORS[chosen])
    at = o.get('AT', LETTERS.index(scene.labels[ap]))
    return dict(C1=c1,C2=c2,C_chosen=chosen,AP=ap,AT=at,Y=at)


def target(base, source, var):
    return scm(base, {var:scm(source)[var]})


def swap(xs,i,j):
    xs=list(xs); xs[i],xs[j]=xs[j],xs[i]; return tuple(xs)


def scene(rng, colors, object_pair=None, query_slot=None):
    if object_pair is None:
        object_pair = tuple(rng.sample(OBJECTS, 2))
    object_1, object_2 = object_pair
    if query_slot is None:
        query_slot = rng.randrange(2)
    color_1, color_2 = rng.choice(tuple(itertools.product(colors, repeat=2)))
    return Scene(object_1, object_2, color_1, color_2, object_pair[query_slot],
                 tuple(rng.sample(colors, 4)), tuple(rng.sample(list(LETTERS), 4)),
                 rng.choice((False, True)))


def other_object(scene):
    return scene.object_2 if scene.query == scene.object_1 else scene.object_1


def other(rng, xs, value):
    return rng.choice([x for x in xs if x!=value])


def split_options(seed=0):
    groups=list(itertools.combinations(COLORS,4)); random.Random(seed).shuffle(groups)
    return {'train':groups[:int(.7*len(groups))], 'cal':groups[int(.7*len(groups)):int(.85*len(groups))],
            'test':groups[int(.85*len(groups)):]}


def controlled(rng, colors, var, object_pair=None):
    b=scene(rng, colors, object_pair)
    if var in ('C1','C2'):
        field = 'color_1' if var == 'C1' else 'color_2'
        obj = b.object_1 if var == 'C1' else b.object_2
        sibling = b.object_2 if var == 'C1' else b.object_1
        # Both clean outputs identical, yet the counterfactual base output differs.
        b=replace(b, color_2=b.color_1, query=obj)
        s=replace(b,query=sibling,**{field:other(rng,colors,getattr(b,field))})
    elif var=='C_chosen':
        b=replace(b, color_2=other(rng,colors,b.color_1))
        s=replace(b, query=other_object(b))
        i=scm(b)['AP']; j=scm(s)['AP']
        s=replace(s,options=swap(s.options,i,j))
    elif var=='AP':
        i=scm(b)['AP']; j=other(rng,range(4),i)
        s=replace(b,options=swap(b.options,i,j),labels=swap(b.labels,i,j))
    elif var=='AT':
        i=scm(b)['AP']; j=other(rng,range(4),i)
        labels = list(b.labels)
        labels[i] = rng.choice([letter for letter in LETTERS if letter not in labels])
        s = replace(b, labels=tuple(labels))
    else:
        raise ValueError(var)
    # Sentence order is a nuisance, not a node. Vary independently.
    s=replace(s,reverse=rng.choice((False,True)))
    bv,sv=scm(b),scm(s)
    assert [v for v in VARS if bv[v]!=sv[v]]==[var]
    assert target(b,s,var)['Y']!=bv['Y']
    return b,s


def pack(b,s,var):
    assert (b.object_1, b.object_2) == (s.object_1, s.object_2)
    assert set(b.options) == set(s.options)
    return {'base':asdict(b),'source':asdict(s),'base_values':scm(b),'source_values':scm(s),
            'targets':{v:target(b,s,v) for v in VARS},'variable':var}


def unpack(d):
    d=dict(d); d['options']=tuple(d['options']); d['labels']=tuple(d['labels']); return Scene(**d)


# Named pair types, just as in the original MCQA dataset.
PAIR_TYPES = (
    'AT_only', 'AP_only', 'C_chosen_only', 'C1_only', 'C2_only',
    'AP_AT', 'C_chosen_AP_AT', 'C1_C_chosen_AP_AT', 'C2_C_chosen_AP_AT',
)


def make_pair(rng, colors, pair_type, index, object_pair=None):
    if pair_type.endswith('_only'):
        var = pair_type[:-5]
        # Include non-selected color changes in the full dataset; the loader
        # keeps only Y-changing pairs for controlled training/calibration.
        if var in ('C1', 'C2') and (index + index // len(OBJECT_PAIRS)) % 2 == 1:
            field = 'color_1' if var == 'C1' else 'color_2'
            query_slot = 1 if var == 'C1' else 0
            base = scene(rng, colors, object_pair, query_slot)
            source = replace(base, **{field: other(rng, colors, getattr(base, field))})
        else:
            base, source = controlled(rng, colors, var, object_pair)
    elif pair_type == 'AP_AT':
        base = scene(rng, colors, object_pair)
        i = scm(base)['AP']
        j = other(rng, range(4), i)
        source = replace(base, options=swap(base.options, i, j))
    elif pair_type == 'C_chosen_AP_AT':
        base = scene(rng, colors, object_pair)
        base = replace(base, color_2=other(rng, colors, base.color_1))
        query = other_object(base)
        source = replace(base, query=query)
    elif pair_type in ('C1_C_chosen_AP_AT', 'C2_C_chosen_AP_AT'):
        field = 'color_1' if pair_type.startswith('C1') else 'color_2'
        query_slot = 0 if pair_type.startswith('C1') else 1
        base = scene(rng, colors, object_pair, query_slot)
        source = replace(base, **{field: other(rng, colors, getattr(base, field))})
    else:
        raise ValueError(pair_type)
    source = replace(source, reverse=rng.choice((False, True)))
    pair = pack(base, source, pair_type.split('_only')[0])
    pair.pop('variable')
    pair['pair_type'] = pair_type
    pair['base_prompt'] = base.render()[0]
    pair['source_prompt'] = source.render()[0]
    changed = []
    for var in VARS:
        if pair['base_values'][var] != pair['source_values'][var]:
            changed.append(var)
    expected = {
        'AT_only': ['AT'], 'AP_only': ['AP'], 'C_chosen_only': ['C_chosen'],
        'C1_only': ['C1'], 'C2_only': ['C2'], 'AP_AT': ['AP','AT'],
        'C_chosen_AP_AT': ['C_chosen','AP','AT'],
        'C1_C_chosen_AP_AT': ['C1','C_chosen','AP','AT'],
        'C2_C_chosen_AP_AT': ['C2','C_chosen','AP','AT'],
    }
    assert changed == expected[pair_type], (pair_type, changed)
    return pair


def generate_dataset(output_dir, seed=0, train_rows=3000, cal_rows=1200, test_rows=1200):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    groups = split_options(seed)
    sizes = {'train':train_rows, 'cal':cal_rows, 'test':test_rows}
    rng = random.Random(seed)
    for split in ('train','cal','test'):
        filename = 'validation' if split == 'cal' else split
        with (output_dir / (filename + '.jsonl')).open('w') as f:
            for pair_type in PAIR_TYPES:
                seen = set()
                i = 0
                # Cycle through every object pair before reusing it. Sample
                # compatible color combinations from this split's color sets.
                object_pairs = list(OBJECT_PAIRS)
                rng.shuffle(object_pairs)
                while i < sizes[split]:
                    objects = object_pairs[i % len(object_pairs)]
                    if rng.random() < 0.5:
                        objects = objects[::-1]
                    pair = make_pair(rng, rng.choice(groups[split]), pair_type, i, objects)
                    key = (pair['base_prompt'], pair['source_prompt'])
                    if key in seen:
                        continue
                    seen.add(key)
                    pair['split'] = filename
                    f.write(json.dumps(pair) + '\n')
                    i += 1
        print(f'[generated] {filename}: {sizes[split]} x {len(PAIR_TYPES)} pairs')


@lru_cache(maxsize=8)
def load_generated_dataset(data_path, split):
    filename = 'validation' if split == 'cal' else split
    path = Path(data_path) / (filename + '.jsonl')
    if not path.exists():
        raise FileNotFoundError(f'{path}: first run python mcqa_generation.py')
    with path.open() as f:
        return [json.loads(line) for line in f]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', default='randomized_two_object_mcqa_diverse')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--train-rows', type=int, default=3000)
    parser.add_argument('--cal-rows', type=int, default=1200)
    parser.add_argument('--test-rows', type=int, default=1200)
    args = parser.parse_args()
    generate_dataset(args.output_dir, args.seed, args.train_rows, args.cal_rows, args.test_rows)


if __name__ == '__main__':
    main()
