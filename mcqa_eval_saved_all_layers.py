"""Evaluate saved SDAS/GDAS handles at the same ordered configurations."""
from itertools import islice
from mcqa_generation import ORDER
from mcqa_neural_net import Engine
from mcqa_config import parse_args, make_banks
from mcqa_train_common import select_layers, valid_configs
from mcqa_gradual_das import handle_path
from mcqa_eval_core_faithfulness import evaluation

def main():
    args = parse_args(stage='eval')
    engine = Engine(args)
    banks = make_banks(engine, args)
    layers = select_layers(args, engine)
    print('[LAYERS]', layers, flush=True)
    configs = list(islice(valid_configs(layers), args.max_configs + 1))
    if not configs or len(configs) > args.max_configs:
        raise ValueError(f'{len(configs)} valid configs; check layer ranges / --max-configs')
    for config in configs:
        paths = {}
        for variable in ORDER:
            path = handle_path(args.root, args.method, args.seed, variable, config)
            if not path.exists():
                raise FileNotFoundError(path)
            paths[variable] = path
        evaluation(engine, args, config, paths, banks)


if __name__ == '__main__':
    main()
