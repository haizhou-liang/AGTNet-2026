"""AGTNet training, validation-based checkpoint selection and evaluation."""
import json
import math
import random
import secrets
import statistics
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler
from AGTNet.model import AGTNet
from lib.data import ROOT, collate, load_data, to_device
from lib.evaluation import compute_all_losses, evaluation


def save_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate(model, items, device, seed, batch_size):
    loader = DataLoader(items, batch_size=batch_size, shuffle=False, collate_fn=collate)
    model.eval()
    with torch.no_grad():
        return evaluation(model, (to_device(b,device) for b in loader), len(loader))


def train_one(args, splits, meta, device, seed, folder):
    setup_seed(seed)
    cfg = dict(ndim=meta['ndim'], K=4, hid_dim=16, te_dim=10, preconvdim=32, nhead=1, nlayer=1,
               grid_size=args.grid_size,radius_multiplier=args.radius_multiplier)
    tau = meta['initial_tau']
    saved = None
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        if saved.get('dataset', 'activity') != args.dataset:
            raise ValueError('Checkpoint dataset mismatch')
        old_cfg = saved.get('model_config', saved.get('config', {}))
        cfg.update({k:old_cfg[k] for k in cfg if k in old_cfg})
        cfg['grid_size']=int(saved['model_state_dict']['grid'].numel())
        cfg['radius_multiplier']=float(old_cfg.get('radius_multiplier',2.0))
        if cfg['ndim'] != meta['ndim']:
            raise ValueError('Checkpoint variable count differs from data')
        tau = float(saved['model_state_dict']['tau_initial'])
    model = AGTNet(SimpleNamespace(**cfg), tau=tau).to(device)
    if saved is not None:
        print(f'Restored checkpoint: grid={cfg["grid_size"]}, radius={cfg["radius_multiplier"]}*tau, initial tau={tau}',flush=True)
    ckpt = folder/'best.ckpt'
    best, best_epoch, history = math.inf, 0, []
    start = time.perf_counter()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    if saved is not None:
        model.load_state_dict(saved['model_state_dict'], strict=True)
        best, best_epoch = float(saved['val_mse']), int(saved['epoch'])
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.)
        sampler = RandomSampler(splits['train'])
        loader = DataLoader(splits['train'], batch_size=args.batch_size, sampler=sampler, collate_fn=collate)
        epochs = min(args.epochs,2) if args.smoke else args.epochs
        for epoch in range(1,epochs+1):
            model.train()
            losses = []
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = compute_all_losses(model, to_device(batch,device))['loss']
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite loss')
                loss.backward()
                if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                    raise FloatingPointError('Nonfinite gradient')
                optimizer.step()
                if not (torch.isfinite(model.tau).all() and (model.tau>0).all()):
                    raise FloatingPointError('Invalid learned scales')
                losses.append(loss.item())
            val = evaluate(model,splits['val'],device,seed,args.batch_size)
            if not math.isfinite(val['mse']):
                raise FloatingPointError('Nonfinite validation MSE')
            if val['mse'] < best:
                best, best_epoch = val['mse'], epoch
                temp = ckpt.with_suffix('.tmp')
                torch.save({'model_state_dict':model.state_dict(), 'epoch':epoch, 'val_mse':best,
                            'model_config':cfg, 'dataset':args.dataset, 'seed':seed,
                            'data_metadata':meta, 'tau_initial':tau},temp)
                temp.replace(ckpt)
            row = {'epoch':epoch,'loss':sum(losses)/len(losses),'val':val}
            history.append(row)
            save_json(folder/'progress.json', dict(state='TRAINING', **row, best_epoch=best_epoch))
            print(f'Seed {seed} epoch {epoch}: val_MSE={val["mse"]:.8f}; best={best:.8f} (epoch {best_epoch})',flush=True)
            if epoch-best_epoch >= args.patience:
                break
        saved = torch.load(ckpt,map_location=device,weights_only=True)
        model.load_state_dict(saved['model_state_dict'],strict=True)
    training_seconds = time.perf_counter()-start
    metrics = {split:evaluate(model,items,device,seed,args.batch_size) for split,items in splits.items()}
    training_seed = saved.get('seed') if args.checkpoint else seed
    result = {'model':'AGTNet','dataset':args.dataset,'seed':training_seed,'status':'COMPLETE',
              'smoke':args.smoke,'mode':'evaluate' if args.checkpoint else 'train',
              'selection':'minimum validation MSE','best_epoch':best_epoch,'best_val_mse':best,
              'epochs_ran':len(history),'metrics':metrics,'history':history,
              'parameters':sum(p.numel() for p in model.parameters()),
              'training_seconds':training_seconds,'device':str(device),'model_config':cfg,
              'training_config':{'batch_size':args.batch_size,'lr':args.lr,'weight_decay':0.,'max_epochs':args.epochs,'patience':args.patience},
              'data_metadata':meta,'tau':model.tau.detach().cpu().tolist(),
              'radius':(model.radius_multiplier*model.tau.detach().cpu()).tolist(),
              'checkpoint':str(args.checkpoint.resolve() if args.checkpoint else ckpt.resolve())}
    if args.checkpoint:
        result['evaluation_seed'] = seed
    save_json(folder/'result.json',result)
    save_json(folder/'progress.json',{'state':'COMPLETE','test':metrics['test']})
    print('TEST',json.dumps(metrics['test']),flush=True)
    return result


def execute(args):
    torch.set_num_threads(1)
    device = torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; specify --device cpu if desired')
    setup_seed(1)
    splits, meta = load_data(args)
    if args.seeds is not None:
        seeds = args.seeds
    elif args.seed is not None:
        seeds = [args.seed+i for i in range(args.runs)]
    else:
        seeds = []
        while len(seeds)<args.runs:
            seed = secrets.randbits(32)
            if seed not in seeds:
                seeds.append(seed)
    parent = args.output_dir or ROOT/'results'
    output = parent/(args.dataset+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True,exist_ok=False)
    save_json(output/'run_config.json',{'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                                      'seeds':seeds,'data':meta,'device':str(device)})
    config_text = 'Configuration restored from checkpoint below' if args.checkpoint else f'Grid={args.grid_size}, radius={args.radius_multiplier}*tau, initial tau={meta["initial_tau"]}'
    print(f'AGTNet | device={device} | data={meta["source"]}\n{config_text}\nOutput: {output}\nSeeds: {seeds}',flush=True)
    records = []
    for seed in seeds:
        folder = output/(f'evaluation_seed{seed}' if args.checkpoint else f'seed{seed}')
        folder.mkdir(exist_ok=False)
        records.append(train_one(args,splits,meta,device,seed,folder))
        summary = {'completed':len(records),'planned':len(seeds),'smoke':args.smoke,'results':[]}
        for metric in ('mse','mae'):
            values = [r['metrics']['test'][metric] for r in records]
            summary[metric] = {'mean':statistics.mean(values),'sample_sd':statistics.stdev(values) if len(values)>1 else None}
        summary['results'] = [
            dict(seed=r['seed'], test=r['metrics']['test'],
                 **({'evaluation_seed':r['evaluation_seed']} if 'evaluation_seed' in r else {}))
            for r in records
        ]
        save_json(output/'summary.json',summary)
    print('Finished:',output,flush=True)
