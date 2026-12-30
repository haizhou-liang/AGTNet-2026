"""Read prepared windows or the existing four-dataset preprocessing pipeline."""
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[1]


def collate(items):
    converted=[]
    for item in items:
        if item['observed_tp'].numel()==0:
            item=dict(item)
            item['observed_tp']=item['observed_tp'].new_zeros(1)
            item['observed_data']=item['observed_data'].new_zeros(1,item['observed_data'].shape[-1])
            item['observed_mask']=torch.zeros_like(item['observed_data'])
        converted.append(item)
    return {key: pad_sequence([item[key] for item in converted], batch_first=True) for key in converted[0]}


def positive_gap_median(items):
    gaps=[]
    for item in items:
        t=item['observed_tp'];mask=item['observed_mask']>0
        for n in range(mask.shape[-1]):
            valid_t=torch.sort(t[mask[:,n]]).values
            delta=valid_t[1:]-valid_t[:-1]
            gaps.append(delta[delta>0])
    values=torch.cat(gaps)
    if not values.numel():
        raise ValueError('No positive same-variable training time gaps; specify --tau')
    return float(values.median()),values.numel()


def to_device(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def load_data(args):
    prepared = args.prepared_data
    if prepared is None and args.data_root is None:
        local = ROOT / 'data' / ('prepared_'+args.dataset+'.pt')
        if local.is_file():
            prepared = local
    if prepared is not None:
        loaded = torch.load(prepared, map_location='cpu', weights_only=True)
        splits, meta = loaded['splits'], dict(loaded['metadata'])
        if meta.get('dataset', 'activity') != args.dataset:
            raise ValueError('Prepared data dataset does not match --dataset')
        if args.history is not None:
            raise ValueError('--history cannot change an already prepared dataset; use --data-root instead')
        source = str(prepared.resolve())
    else:
        root = args.data_root or ROOT/'data'
        root = root.resolve()
        # Refuse any loader path that could download or process into the input directory.
        names = {'activity': ['data.pt'], 'physionet': ['set-a_0.0.pt','set-b_0.0.pt','set-c_0.0.pt'],
                 'ushcn': ['ushcn.pt'], 'mimic': ['mimic.pt']}[args.dataset]
        for name in names:
            path = root/args.dataset/'processed'/name
            if not path.is_file():
                raise FileNotFoundError(f'Missing processed data: {path}. Use --data-root or --prepared-data.')
        from lib import parse_datasets
        parse_datasets.DATA_ROOT = root
        history = args.history if args.history is not None else (3000 if args.dataset == 'activity' else 24)
        config = SimpleNamespace(dataset=args.dataset, align='variate', history=history,
                                 n=100000000, batch_size=args.batch_size, device=torch.device('cpu'),
                                 train_only_normalization=True, quantization=0.0)
        result = parse_datasets.parse_datasets(config)
        splits = {}
        for split, key in [('train','train_eval_dataloader'),('val','val_dataloader'),('test','test_dataloader')]:
            loader = result[key].gi_frame.f_locals['iterable']
            splits[split] = [{k:v.squeeze(0).clone() for k,v in loader.collate_fn([item]).items()} for item in loader.dataset]
        meta = {'dataset': args.dataset, 'history': history, 'train_only_normalization': True,
                'data_min': result['data_min'].tolist(), 'data_max': result['data_max'].tolist(),
                'time_normalizer': float(result['time_max'])}
        source = str(root)
    if set(splits) != {'train','val','test'} or any(not items for items in splits.values()):
        raise ValueError('Require nonempty train, val and test splits')
    ndim = splits['train'][0]['observed_data'].shape[-1]
    if args.tau is not None:
        initial_tau=args.tau;policy='explicit'
    elif args.dataset=='activity' and args.tau_policy=='auto':
        initial_tau=.016;policy='activity_64ms'
    else:
        # Before smoke truncation. Sort times solely to measure chronological gaps;
        # actual observations, inputs and labels retain their frozen order.
        initial_tau,count=positive_gap_median(splits['train'])
        meta['positive_training_gap_count']=count
        policy='training_same_variable_positive_gap_median'
    meta.update(initial_tau=initial_tau,tau_policy=policy)
    if args.smoke:
        splits = {key:items[:64] for key,items in splits.items()}
    meta.update(source=source, split_sizes={key:len(items) for key,items in splits.items()}, ndim=ndim)
    return splits, meta
