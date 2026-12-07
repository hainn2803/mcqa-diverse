#!/usr/bin/env python3
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

VARIABLES = ('O1_swap', 'O2_swap', 'O3_swap', 'Q', 'AP', 'AT')
LABELS = ('O1', 'O2', 'O3', 'Q', 'AP', 'AT')
CMAP = LinearSegmentedColormap.from_list('paper_blue', ['#f5f8ff', '#1b64a2'])
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})



# (plot_extension) [hnn7@cbsum1c3b003 two_object_mcqa_diverse]$ python3 plot_mcqa_3objects_cal_iia.py 
# Read 192 handles from results_mcqa_3objects_v4_full_balanced_sdas_seed0
# O1_swap: best=0.9950, threshold=0.9450, promising=[0, 1, 2, 3, 4]
# O2_swap: best=0.9950, threshold=0.9450, promising=[0, 1, 2, 3, 4, 5]
# O3_swap: best=0.9950, threshold=0.9450, promising=[0, 1, 2, 3, 4]
# Q: best=0.8875, threshold=0.8375, promising=[8]
# AP: best=0.9875, threshold=0.9375, promising=[11, 12, 13, 14]
# AT: best=0.9850, threshold=0.9350, promising=[23, 24, 25, 26, 27, 28, 29, 30]


O_LAYERS = [0, 1, 2, 3, 4]

MANUAL_LAYERS = {
    'O1_swap': O_LAYERS,
    'O2_swap': O_LAYERS,
    'O3_swap': O_LAYERS,
    'Q': [8],
    'AP': [10, 11, 12, 13, 14],
    'AT': list(range(24, 31)),
}


def read_scores(root, seed, n_layers):
    handles = root / 'trained_handles'
    if not handles.is_dir():
        raise FileNotFoundError(handles)
    values = {}
    for path in sorted(handles.rglob('metrics.json')):
        match = re.fullmatch(r'(O[123](?:_swap)?|Q|AP|AT)_L(\d+)', path.relative_to(handles).parts[0])
        if match is None:
            continue
        var = match.group(1)
        if var in ('O1', 'O2', 'O3'):
            var += '_swap'
        layer = int(match.group(2))
        with path.open() as f:
            summary = json.load(f)['summary']
        actual_var = summary['variable']
        if actual_var in ('O1', 'O2', 'O3'):
            actual_var += '_swap'
        if actual_var != var or int(summary['layer']) != layer or int(summary['seed']) != seed:
            raise ValueError(f'Inconsistent metadata: {path}')
        score = float(summary['cal_iia'])
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f'Invalid cal_iia: {path}')
        key = (var, layer)
        if key in values:
            raise ValueError(f'Duplicate handle: {key}, {path}')
        values[key] = score
    if not values:
        raise ValueError(f'No handle metrics found under {handles}')
    if n_layers is None:
        n_layers = max(layer for var, layer in values) + 1
    layers = list(range(n_layers))
    expected = {(var, layer) for var in VARIABLES for layer in layers}
    missing = sorted(expected - values.keys())
    extra = sorted(values.keys() - expected)
    if missing or extra:
        raise ValueError(f'{root}: missing={missing}, unexpected={extra}')
    matrix = np.array([[values[var, layer] for layer in layers] for var in VARIABLES])
    print(f'Read {len(values)} handles from {root}')
    return matrix, layers


def plot_heatmap(scores, layers, selected, output, name, highlight):
    n_vars, n_layers = scores.shape
    height = 1.269 + n_vars * (2.7 * 0.53 / 2)
    width = max(16, n_layers * 0.60)
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(left=0.055, right=0.98, top=1 - 0.189 / height,
                        bottom=1.08 / height)
    ax.pcolormesh(scores, cmap=CMAP, vmin=0, vmax=1,
                  edgecolors='white', linewidth=0.5)
    ax.set_xlim(0, n_layers)
    ax.set_ylim(n_vars, 0)
    ax.set_xticks(np.arange(n_layers) + 0.5, labels=layers, fontsize=10)
    ax.set_yticks(np.arange(n_vars) + 0.5, labels=LABELS, fontsize=14, fontweight='bold')
    ax.set_xlabel('Layer', fontsize=12, labelpad=7)
    ax.tick_params(axis='both', length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(n_vars):
        for j in range(n_layers):
            value = scores[i, j]
            ax.text(j + 0.5, i + 0.5, f'{100 * value:.1f}', ha='center', va='center',
                    fontsize=10, color='white' if value >= 0.65 else '#222222')
        if highlight:
            groups = np.split(selected[i], np.where(np.diff(selected[i]) != 1)[0] + 1)
            for group in groups:
                if len(group):
                    start, end = group[0], group[-1]
                    ax.add_patch(Rectangle((start + 0.03, i + 0.03), end - start + 0.94,
                                           0.94, fill=False, edgecolor='#C62828',
                                           linewidth=2, zorder=10))
    cax = fig.add_axes([0.28, 0.216 / height, 0.44, 0.1755 / height])
    for i, value in enumerate(np.linspace(0, 1, 20)):
        cax.add_patch(Rectangle((i, 0), 0.72, 1, facecolor=CMAP(value), edgecolor='none'))
    cax.set_xlim(0, 19.72)
    cax.set_ylim(0, 1)
    cax.axis('off')
    cax.text(-0.6, 0.5, '0%', ha='right', va='center', fontsize=11, color='#666666')
    cax.text(20.2, 0.5, '100%', ha='left', va='center', fontsize=11, color='#666666')
    suffix = 'promising_layers' if highlight else 'annotated'
    for ext in ('png', 'pdf'):
        path = output / f'{name}_{suffix}.{ext}'
        fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=0.05, facecolor='white')
        print(f'Saved: {path}')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--method', choices=('sdas', 'gdas_222222'), default='sdas')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--n-layers', type=int, default=None)
    parser.add_argument('--alpha', type=float, default=0.05)
    parser.add_argument('--output', type=Path, default=Path('figures/cal_iia_3objects_v4'))
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Invalid alpha or duplicate seeds')
    matrices = []
    n_layers = args.n_layers
    for seed in args.seeds:
        root = args.root / f'results_mcqa_3objects_v4_full_balanced_{args.method}_seed{seed}'
        matrix, layers = read_scores(root, seed, n_layers)
        n_layers = len(layers)
        matrices.append(matrix)
    all_scores = np.stack(matrices)
    scores = all_scores.mean(axis=0)
    std = all_scores.std(axis=0, ddof=1) if len(matrices) > 1 else np.full_like(scores, np.nan)

    selected = []

    for i, var in enumerate(VARIABLES):
        best = scores[i].max()
        threshold = best - args.alpha

        if var in MANUAL_LAYERS:
            indices = np.array(sorted(set(MANUAL_LAYERS[var])), dtype=int)
        else:
            indices = np.flatnonzero(
                scores[i] >= threshold - 1e-12
            )

        assert np.all((indices >= 0) & (indices < len(layers)))
        selected.append(indices)

        print(f'{var}: selected layers = {indices.tolist()}')

        print(f'{var}: best={best:.4f}, threshold={threshold:.4f}, promising={indices.tolist()}')
    common_o = set(selected[0]) & set(selected[1]) & set(selected[2])
    print(f'Common O layers: {sorted(common_o)}')
    print(f'Grid size with shared O layer: {len(common_o) * len(selected[3]) * len(selected[4]) * len(selected[5])}')
    args.output.mkdir(parents=True, exist_ok=True)
    name = f'mcqa_3objects_v4_{args.method}_seeds' + '-'.join(map(str, args.seeds))
    with (args.output / f'{name}_summary.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['variable', 'layer', 'n_seeds', 'mean_cal_iia', 'std_cal_iia', 'promising'])
        for i, var in enumerate(VARIABLES):
            for j, layer in enumerate(layers):
                writer.writerow([var, layer, len(matrices), scores[i, j], std[i, j] if len(matrices) > 1 else '', j in selected[i]])
    for highlight in (False, True):
        plot_heatmap(scores, layers, selected, args.output, name, highlight)


if __name__ == '__main__':
    main()
