#!/usr/bin/env python3
"""Analyze FP full-vector or SDAS predictions without running the model."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def analyze(folder, positions=None, layers=None):
    folder = Path(folder)
    pairs = {}
    with (folder / 'pairs.jsonl').open() as f:
        for line in f:
            p = json.loads(line)
            pairs[str(p['pair_id'])] = p
    counts = defaultdict(lambda: [0, 0, 0, 0, 0])
    with (folder / 'predictions.csv').open() as f:
        for row in csv.DictReader(f):
            position, layer = row['position'], int(row['layer'])
            if positions and position not in positions:
                continue
            if layers and layer not in layers:
                continue
            p = pairs[row['pair_id']]
            b, s = p['base'], p['source']
            transition = f"{b['FP']}->{s['FP']}"
            assert b['FP'] != s['FP'] and b['X'] == s['X']
            assert b['Y'] == s['Y'] and p['y_cf'] != b['Y']
            assert int(row['base_FP']) == b['FP'] and int(row['source_FP']) == s['FP']
            assert row['Y_cf'] == p['y_cf'] and row['Y_base'] == b['Y']
            hit = row['Y_pred'] == row['Y_cf']
            base = row['Y_pred'] == row['Y_base']
            raw = int(row['raw_is_cf'])
            groups = [('all', 'all'), ('transition', transition), ('query', b['X']),
                      ('transition_query', f"{transition}/{b['X']}")]
            if 'cf_object' in p:
                groups.append(('cf_object', p['cf_object']))
                groups.append(('query_cf_object', f"{b['X']}/{p['cf_object']}"))
            for group, value in groups:
                c = counts[(position, layer, group, value)]
                c[0] += 1
                c[1] += hit
                c[2] += base
                c[3] += not (hit or base)
                c[4] += raw
    if not counts:
        raise ValueError('No predictions matched')
    rows = []
    for key, c in sorted(counts.items()):
        pos, layer, group, value = key
        n, cf, base, other, raw = c
        rows.append(dict(position=pos, layer=layer, group=group, value=value, n=n,
                         n_cf=cf, n_base=base, n_other=other, iia=cf/n,
                         base_retention=base/n, other_rate=other/n, raw_iia=raw/n))
    path = folder / 'fp_breakdown.csv'
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['position']:17s} L{r['layer']:02d} {r['group']:18s} {r['value']:13s} "
              f"IIA={r['iia']:7.2%} ({r['n_cf']}/{r['n']}) base={r['base_retention']:7.2%}")
    print('Saved:', path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='results_fp_diverse_full_vector_seed0')
    parser.add_argument('--positions', nargs='+')
    parser.add_argument('--layers', nargs='+', type=int)
    args = parser.parse_args()
    analyze(args.input, args.positions, args.layers)
