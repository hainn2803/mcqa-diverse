"""Train independent SDAS handles for every variable and layer."""
from mcqa_generation import ORDER
from mcqa_neural_net import Engine
from mcqa_config import parse_args, make_banks, training_banks
from mcqa_train_common import train_handle, parse_layers, summary

def main():
    args = parse_args(method='standard', stage='train')
    engine = Engine(args)
    banks = make_banks(engine, args)
    for variable in ORDER:
        spec = getattr(args, variable + '_layers')
        layers = parse_layers('all' if spec == 'auto' else spec, len(engine.layers))
        data = training_banks(banks, args, variable)
        for layer in layers:
            train_handle(engine, args, variable, {variable: layer}, data, {})
            summary(args.root, args.method, args.seed)


if __name__ == '__main__':
    main()
