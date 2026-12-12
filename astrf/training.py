"""Full-data ASTRF recipes: inspect, train spatial, cache anchors, train temporal."""
import argparse
from dataclasses import fields
import hashlib
from importlib.resources import files
import json
from pathlib import Path

import torch

from .presets import VARIANTS
from prist_ris.anchor_cache import write_spatial_anchor_cache, make_anchor_cache_loader
from prist_ris.checkpoint import load_checkpoint
from prist_ris.data import make_loader, resolve_dataset_source
from prist_ris.engine import TrainingConfig, train, require_checkpoint_contract
from prist_ris.models import build_model
from prist_ris.prior import RidgePrior


def read_recipe(variant, seed):
    return json.loads(files('astrf').joinpath(f'configs/training/{variant}_seed{seed}.json').read_text())


def training_config(recipe, stage):
    values = dict(recipe['stages'][stage]['config'])
    valid = {f.name for f in fields(TrainingConfig)}
    if values.keys() - valid:
        raise ValueError('Unknown archived configuration fields')
    for name in ['blocks_per_stage','target_blocks']:
        if values.get(name) is not None:
            values[name] = tuple(values[name])
    return TrainingConfig(**values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','spatial','cache','temporal'])
    parser.add_argument('--variant',choices=VARIANTS,required=True)
    parser.add_argument('--seed',type=int,choices=[123,456,789],default=123)
    parser.add_argument('--data-root',type=Path)
    parser.add_argument('--output-root',type=Path,default=Path('runs/reproduction'))
    parser.add_argument('--ridge-dir',type=Path,default=Path('assets/ridge'))
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--workers',type=int,default=0)
    args = parser.parse_args()
    recipe = read_recipe(args.variant,args.seed)
    root = args.output_root/f'{args.variant}_seed{args.seed}'
    if args.action == 'plan':
        print(json.dumps({'variant':args.variant,'seed':args.seed,'fraction':1.0,
                          'output':str(root),'stages':{s:{k:v for k,v in item.items() if k!='indices'}
                          for s,item in recipe['stages'].items()},
                          'train_index_order':'manifest' if recipe['stages']['spatial']['indices'] is not None else 'dataset order',
                          'test_split_used':False},indent=2))
        return
    if args.data_root is None:
        parser.error('--data-root is required for execution')
    prior_path = args.ridge_dir/f"{recipe['ridge_sha256']}.npz"
    if hashlib.sha256(prior_path.read_bytes()).hexdigest()!=recipe['ridge_sha256']:
        raise ValueError('Ridge asset mismatch')
    prior = RidgePrior.load(prior_path)
    if prior.fit_split!='train' or prior.target_blocks!=(0,3):
        raise ValueError('Expected TRAIN-fitted q0/q3 Ridge')
    indices = recipe['stages']['spatial']['indices']
    if indices is not None and (len(indices)!=20000 or set(indices)!=set(range(20000))):
        raise ValueError('Full-data recipe must cover each TRAIN sample exactly once')
    spatial_path = root/'spatial/checkpoints/best_checkpoint.pth'
    device = torch.device(args.device)
    if args.action in ['spatial','cache']:
        stage = recipe['stages']['spatial']
        loaders = {split:make_loader(args.data_root,'mobility',split,
                   batch_size=stage['batch_size'] if split=='train' else stage['validation_batch_size'],
                   workers=args.workers,seed=args.seed,indices=indices if split=='train' else None,
                   shuffle=args.action=='spatial' and split=='train')
                   for split in ['train','validation']}
        if args.action == 'cache':
            if any((root/'cache'/f'{split}.h5').exists() for split in loaders):
                raise FileExistsError('Cache already exists; use a fresh output root')
            state = load_checkpoint(spatial_path,device)
            require_checkpoint_contract(state,'cache',expected_domain='mobility')
            model = build_model(**state['model_config']).to(device).eval()
            model.load_state_dict(state['model_state'],strict=True)
            for split,loader in loaders.items():
                write_spatial_anchor_cache(root/'cache'/f'{split}.h5',model=model,prior=prior,
                    loader=loader,device=device,split=split,checkpoint_path=spatial_path,
                    prior_path=prior_path,sample_provenance={'test_split_used':False,'seed':args.seed},
                    expected_sample_count=20000 if split=='train' else 1800)
            print('TRAIN and VALIDATION anchor caches created')
            return
    else:
        stage = recipe['stages']['temporal']
        loaders = {split:make_anchor_cache_loader(root/'cache'/f'{split}.h5',
                   resolve_dataset_source(args.data_root,'mobility',split),
                   expected_checkpoint=spatial_path,expected_prior=prior_path,
                   batch_size=stage['batch_size'] if split=='train' else stage['validation_batch_size'],
                   workers=args.workers,seed=args.seed,shuffle=split=='train')
                   for split in ['train','validation']}
        indices = list(loaders['train'].dataset.source_dataset.indices)
    result = train(training_config(recipe,args.action),loaders['train'],loaders['validation'],
                   run_dir=root/args.action,device=device,prior_path=prior_path,
                   spatial_reference=spatial_path if args.action=='temporal' else None,
                   sample_indices=indices,experiment_spec={'variant':args.variant,'seed':args.seed,
                   'stage':args.action,'fraction':1.0,'test_split_used':False,
                   'source_config_sha256':stage['source_config_sha256']})
    print(json.dumps(result,indent=2,default=str))


if __name__=='__main__':
    main()
