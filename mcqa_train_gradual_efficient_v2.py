"""Train GDAS in reverse causal order on promising layers."""
from itertools import islice
from mcqa_generation import ORDER, DESC
from mcqa_neural_net import Engine
from mcqa_config import parse_args, make_banks, training_banks
from mcqa_train_common import train_handle, select_layers, valid_configs, summary
from mcqa_gradual_das import handle_path

def main():
    args = parse_args(stage='train')
    if args.method == 'standard':
        raise ValueError('Specify --method, e.g. 222222')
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
            dependencies = {}
            for downstream in DESC[variable]:
                dependencies[downstream] = paths[downstream]
            data = training_banks(banks, args, variable)
            paths[variable] = train_handle(engine, args, variable, config, data, dependencies)
            summary(args.root, args.method, args.seed)


if __name__ == '__main__':
    main()
