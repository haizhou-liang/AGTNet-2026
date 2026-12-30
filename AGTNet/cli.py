"""Command-line options for AGTNet only."""
import argparse
import math
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description='Train or evaluate AGTNet; A grid points, A learned scales, radius=k*tau.')
    parser.add_argument('--model', choices=['AGTNet'], default='AGTNet')
    parser.add_argument('--dataset', choices=['activity', 'physionet', 'ushcn', 'mimic'], default='activity')
    parser.add_argument('--data-root', type=Path, help='Root containing processed dataset directories; read-only.')
    parser.add_argument('--prepared-data', type=Path, help='Prepared tensor file with splits and metadata.')
    parser.add_argument('--output-dir', type=Path, help='Parent for new timestamped run directories.')
    parser.add_argument('--device', default='auto', help='auto, cpu, or cuda:0')
    parser.add_argument('--runs', type=int, default=1)
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument('--seed', type=int, help='First seed; subsequent runs use seed+1, seed+2, ...')
    seeds.add_argument('--seeds', type=int, nargs='+', help='Explicit seeds; length must equal --runs.')
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--patience', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--grid-size', type=int, default=48, help='Reference points and learned scale count (>=2).')
    parser.add_argument('--radius-multiplier', type=float, default=2., help='Coupled radius coefficient k in r_j=k*tau_j.')
    parser.add_argument('--tau-policy', choices=['auto','train-median'], default='auto', help='auto: Activity .016; other datasets use training positive-gap median.')
    parser.add_argument('--tau', type=float, help='Initial local scale in input timestamp units; Activity default 0.016.')
    parser.add_argument('--history', type=float, help='History in source units: Activity ms, clinical hours, USHCN months.')
    parser.add_argument('--checkpoint', type=Path, help='Evaluate saved best weights without training.')
    parser.add_argument('--smoke', action='store_true', help='At most two epochs on 64 windows/split; not a formal result.')
    args = parser.parse_args()
    for name in ('runs', 'epochs', 'patience', 'batch_size'):
        if getattr(args, name) < 1:
            parser.error(name+' must be positive')
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('--lr must be finite and positive')
    if args.history is not None and (not math.isfinite(args.history) or args.history <= 0):
        parser.error('--history must be finite and positive')
    if args.tau is not None and (not math.isfinite(args.tau) or args.tau <= 0):
        parser.error('--tau must be finite and positive')
    if args.grid_size < 2:
        parser.error('--grid-size must be >=2')
    if not math.isfinite(args.radius_multiplier) or args.radius_multiplier <= 0:
        parser.error('--radius-multiplier must be finite and positive')
    if args.tau is not None and args.tau_policy != 'auto':
        parser.error('--tau overrides auto; do not combine with --tau-policy train-median')
    if args.history is not None and args.dataset in ('activity','ushcn'):
        if not args.history.is_integer():
            parser.error('--history must be an integer for Activity or USHCN')
        args.history = int(args.history)
    if args.data_root and args.prepared_data:
        parser.error('Use either --data-root or --prepared-data.')
    if args.seeds is not None and len(args.seeds) != args.runs:
        parser.error('--seeds length must equal --runs')
    chosen = args.seeds if args.seeds is not None else ([args.seed+i for i in range(args.runs)] if args.seed is not None else [])
    if any(s < 0 or s >= 2**32 for s in chosen) or len(chosen) != len(set(chosen)):
        parser.error('Seeds must be unique integers in [0, 2**32).')
    if args.checkpoint and args.runs != 1:
        parser.error('Checkpoint evaluation requires --runs 1')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    from .experiment import execute
    execute(args)
