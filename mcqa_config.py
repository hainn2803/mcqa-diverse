"""CLI and cached pair banks shared by all entry points."""
import argparse

from mcqa_generation import VARS
from mcqa_load_randomized import make_bank

def parse_args(method=None, stage=None):
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='meta-llama/Llama-3.1-8B')
    p.add_argument('--data-path',default='randomized_two_object_mcqa_diverse')
    p.add_argument('--root',default='runs_two_object_mcqa_diverse'); p.add_argument('--seed',type=int,default=0)
    p.add_argument('--method',default='standard',help='standard or six digits, e.g. 020202 (replay, readout per descendant distance)')
    p.add_argument('--stage',choices=['train','eval','all','data'],default='train')
    p.add_argument('--device',default='cuda'); p.add_argument('--dtype',choices=['bf16','fp16','fp32'],default='bf16')
    p.add_argument('--output-space',choices=['full','az'],default='full')
    p.add_argument('--clean-filter',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--train-size',type=int,default=1000); p.add_argument('--cal-size',type=int,default=400); p.add_argument('--test-size',type=int,default=400)
    p.add_argument('--readout-train-size',type=int,default=1300); p.add_argument('--readout-val-size',type=int,default=520)
    p.add_argument('--epochs',type=int,default=20); p.add_argument('--readout-epochs',type=int,default=50)
    p.add_argument('--dim',type=int,default=128); p.add_argument('--lr',type=float,default=.01)
    p.add_argument('--train-batch-size',type=int,default=4); p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--margin',type=float,default=.05); p.add_argument('--top-k',type=int,default=0)
    p.add_argument('--max-configs',type=int,default=100); p.add_argument('--force',action='store_true')
    p.add_argument('--test-modes',default='mixed,sensitive,controlled')
    p.add_argument('--skip-handle-test',action='store_true')
    for v in VARS:
        p.add_argument('--'+v.lower().replace('_','-')+'-layers',dest=v+'_layers',default=None,help='all, auto, or 0,2,4-7')
    args=p.parse_args()
    if method is not None: args.method=method
    if stage is not None: args.stage=stage
    if not set(args.test_modes.split(',')) <= {'mixed','sensitive','controlled'}:
        p.error('test modes must be mixed, sensitive, or controlled')
    if args.method=='standard': args.loss=[0]*6
    elif len(args.method)==6 and args.method.isdigit(): args.loss=list(map(int,args.method))
    else: p.error('method must be standard or six numeric coefficients')
    if min(args.train_size,args.cal_size,args.test_size,args.epochs,args.readout_epochs,args.readout_train_size,args.readout_val_size,args.dim,args.batch_size,args.train_batch_size)<1: p.error('sizes/epochs/dim must be positive')
    if args.margin<0 or args.top_k<0 or args.max_configs<1: p.error('invalid selection settings')
    for v in VARS:
        if getattr(args,v+'_layers') is None:
            setattr(args,v+'_layers','all' if args.method=='standard' and args.stage=='train' else 'auto')
    return args


def make_banks(engine, args):
    cache = {}

    def banks(var, split, mode, size):
        key = (var, split, mode, size)
        if key not in cache:
            cache[key] = make_bank(engine, args, split, var, mode, size)
        return cache[key]

    return banks


def training_banks(banks, args, var):
    train = banks(var, 'train', 'controlled', args.train_size)
    cal = banks(var, 'cal', 'controlled', args.cal_size)
    test = None
    if not args.skip_handle_test:
        test = banks(var, 'test', 'mixed', args.test_size)
    return train, cal, test
