"""Select shared-object-layer configurations and train missing SDAS candidates."""
import hashlib
import itertools
import json
import subprocess
import sys
from pathlib import Path

import mcqa_relative_dataset_3objects as data
import mcqa_relative_sdas_3objects as sdas
import mcqa_relative_if_3objects as iff
import mcqa_relative_gdas_3objects as gdas

VARS, OBJECT_VARS = data.VARS, data.OBJECT_VARS
METHODS = ['SDAS', 'original', 'readout', 'full']
SUPPORTED_METHODS = METHODS + list(gdas.METHOD_WEIGHTS.values())
SWEEPS = {'O': list(range(7)), 'Q': list(range(4, 13)),
          'AP': list(range(7, 16)), 'AT': list(range(17, 32))}


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def overrides_for(args):
    return {v: getattr(args, v.lower()+'_layers', None) for v in SWEEPS}


def tag_for(c):
    return '_'.join(f'{v}L{c[v]}' for v in VARS)


def configs_for(root, config_file=None, overrides=None):
    if config_file:
        configs = json.loads(Path(config_file).read_text())
        if isinstance(configs, dict):
            configs = [configs]
    else:
        layers = json.loads((root/'promising_layers.json').read_text())
        if set(layers) != set(VARS):
            raise ValueError('Complete SDAS sweep first')
        common = sorted(set.intersection(*(set(layers[v]['layers']) for v in OBJECT_VARS)))
        selected = {'O': common, **{v: layers[v]['layers'] for v in ('Q','AP','AT')}}
        for v, values in (overrides or {}).items():
            if values is not None:
                selected[v] = sorted(set(values))
        configs = []
        for o, q, ap, at in itertools.product(*(selected[v] for v in ('O','Q','AP','AT'))):
            if o < q < ap < at:
                configs.append(dict(zip(VARS, [o]*len(OBJECT_VARS)+[q, ap, at])))
    if not configs:
        raise ValueError('No configurations')
    for c in configs:
        if set(c) != set(VARS) or not all(type(x) is int and x >= 0 for x in c.values()) or not iff.ordered(c):
            raise ValueError(f'Invalid configuration: {c}')
        if len({c[v] for v in OBJECT_VARS}) != 1:
            raise ValueError('O1-O3 must share one layer')
    return list({key(c): c for c in configs}.values())


def effective_deps(var, weights):
    return gdas.active_weights(var, weights)


def plan_counts(configs, methods):
    unique = {v: set() for v in VARS}
    for method in methods:
        if method == 'SDAS':
            continue
        for c in configs:
            ids = {'AT': ('SDAS', 'AT', c['AT'])}
            for v in ['AP','Q',*OBJECT_VARS]:
                w = effective_deps(v, method)
                deps = tuple((d, tuple(pair), ids[d]) for d,pair in w.items())
                ids[v] = (v,c[v],deps)
                unique[v].add(ids[v])
    return {v:len(s) for v,s in unique.items()}


def ensure_sdas(args):
    """Only train missing (variable, layer) checkpoints, using existing SDAS settings."""
    root, dataset = Path(args.sdas_root), Path(args.dataset)
    here = Path(__file__).resolve().parent
    overrides = overrides_for(args)
    if args.config and any(x is not None for x in overrides.values()):
        raise ValueError('Use --config or layer overrides, not both')
    if args.config:
        configs = configs_for(root, args.config)
        required = {v: sorted({c[v] for c in configs}) for v in VARS}
    else:
        required = {}
        for v in VARS:
            stage = 'O' if v in OBJECT_VARS else v
            ls = overrides[stage] if overrides[stage] is not None else SWEEPS[stage]
            required[v] = sorted(set(ls))
            if not ls or min(ls) < 0:
                raise ValueError(f'Invalid layers for {v}')
    if not (dataset/'metadata.json').exists():
        subprocess.run([sys.executable,str(here/'mcqa_relative_dataset_3objects.py'),
                        '--output',str(dataset),'--seed',str(args.seed),'--split-seed','0',
                        '--max-candidates','500000'], check=True)
    meta = json.loads((dataset/'metadata.json').read_text())
    settings = dict(model=meta['model'], dtype=meta['dtype'], seed=args.seed, dim=128,
                    epochs=20, lr=.01, loss='full_vocab', train_batch_size=8, eval_batch_size=16)
    if (root/'settings.json').exists():
        settings = json.loads((root/'settings.json').read_text())
        if settings['dataset_sha256'] != data.sha(dataset/'metadata.json'):
            raise ValueError('Existing SDAS dataset differs')
        if settings['seed'] != args.seed:
            raise ValueError('Existing SDAS seed differs')
    for v in ['Q','AT','AP',*OBJECT_VARS]:
        missing = []
        for l in required[v]:
            folder = root/'trained_handles'/f'{v}_L{l}'
            if not (folder/'das.pt').exists() or not (folder/'metrics.json').exists():
                missing.append(l)
        if not missing:
            print('[SDAS REUSE]',v,required[v],flush=True)
            continue
        cmd = [sys.executable,str(here/'mcqa_relative_sdas_3objects.py'),
               '--dataset',str(dataset),'--output',str(root),'--device',args.device,
               '--variables',v,'--layers',*map(str,missing)]
        for name in ('model','dtype','seed','dim','epochs','lr','loss','train_batch_size','eval_batch_size'):
            cmd.extend(['--'+name.replace('_','-'),str(settings[name])])
        print('[SDAS MISSING]',v,missing,flush=True)
        subprocess.run(cmd,check=True)
    sdas.write_summary(root,.05,plot=False)
