"""ASTRF training by labeled-data percentage: inspect, train spatial, cache anchors, train temporal."""
import argparse
from dataclasses import fields
import hashlib
from importlib.resources import files
import json
from pathlib import Path

import torch

from .presets import VARIANTS
from .core.anchor_cache import write_spatial_anchor_cache, make_anchor_cache_loader
from .core.checkpoint import load_checkpoint
from .core.data import make_loader, resolve_dataset_source
from .core.engine import TrainingConfig, train, require_checkpoint_contract
from .core.models import build_model
from .core.prior import RidgePrior


def read_recipe(variant, seed, fraction=100, subset_dir=Path("assets/subsets")):
    """Use the recorded full-run settings with the matching TRAIN subset."""
    if variant not in VARIANTS or seed not in (123, 456, 789):
        raise ValueError("Unknown ASTRF variant or seed")
    if fraction not in (10, 25, 50, 100):
        raise ValueError("Expected a training percentage of 10, 25, 50 or 100")
    configs = files("astrf").joinpath("configs")
    recipe = json.loads(configs.joinpath(f"training/{variant}_seed{seed}.json").read_text())
    if fraction == 100:
        return recipe
    if variant == "ASTRF-L":
        raise ValueError("For reduced-data ASTRF-L, use supplement.py (docs/SUPPLEMENT.md)")

    # Both stages use the same hyperparameters as the corresponding full run.
    matches = json.loads(configs.joinpath("manifests/dp_subsets.json").read_text())
    match = matches[f"{fraction}_{seed}"]
    manifest = json.loads((Path(subset_dir) / f"data_efficiency_seed{seed}.json").read_text())
    indices = manifest["fractions"][f"{fraction / 100:.2f}"]
    digest = hashlib.sha256(json.dumps(indices, separators=(",", ":")).encode()).hexdigest()
    if (manifest["seed"] != seed or manifest.get("test_split_used", False) or len(indices) != 200 * fraction
            or len(set(indices)) != len(indices) or digest != match["indices_sha256"]):
        raise ValueError("TRAIN subset or sample order differs from the paper run")
    recipe.update(fraction=fraction / 100, **match)
    recipe["stages"]["spatial"]["indices"] = indices
    return recipe


def run_name(variant, seed, fraction):
    prefix = variant if fraction == 100 else f"{variant}_f{fraction:03d}"
    return f"{prefix}_seed{seed}"


def check_prior(recipe, path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != recipe["ridge_sha256"]:
        raise ValueError("Ridge asset mismatch")
    prior = RidgePrior.load(path)
    meta = prior.metadata()
    if prior.fit_split != "train" or prior.target_blocks != (0, 3) or meta.get("test_split_used"):
        raise ValueError("Expected TRAIN-fitted q0/q3 Ridge")
    if recipe["fraction"] < 1 and (
        meta["seed"] != recipe["seed"] or meta["fraction"] != recipe["fraction"]
        or meta["indices_hash"] != recipe["indices_sha256"]
        or meta["sample_count"] != len(recipe["stages"]["spatial"]["indices"])
    ):
        raise ValueError("Ridge fit does not match the selected TRAIN subset")
    return prior


def training_config(recipe, stage):
    values = dict(recipe['stages'][stage]['config'])
    valid = {f.name for f in fields(TrainingConfig)}
    if values.keys() - valid:
        raise ValueError('Unknown training configuration fields')
    for name in ['blocks_per_stage','target_blocks']:
        if values.get(name) is not None:
            values[name] = tuple(values[name])
    return TrainingConfig(**values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','spatial','cache','temporal'])
    parser.add_argument('--variant',choices=VARIANTS,required=True)
    parser.add_argument('--seed',type=int,choices=[123,456,789],default=123)
    parser.add_argument('--fraction', type=int, choices=[10,25,50,100], default=100,
                        help='TRAIN percentage for D/P (default 100)')
    parser.add_argument('--subset-dir', type=Path, default=Path('assets/subsets'))
    parser.add_argument('--data-root',type=Path)
    parser.add_argument('--output-root',type=Path,default=Path('runs/reproduction'))
    parser.add_argument('--ridge-dir',type=Path,default=Path('assets/ridge'))
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--workers',type=int,default=0)
    args = parser.parse_args()
    recipe = read_recipe(args.variant, args.seed, args.fraction, args.subset_dir)
    root = args.output_root / run_name(args.variant, args.seed, args.fraction)
    indices = recipe['stages']['spatial']['indices']
    count = 200 * args.fraction
    if indices is not None and (len(indices) != count or len(set(indices)) != count
                                or min(indices) < 0 or max(indices) >= 20000):
        raise ValueError('TRAIN sample count or indices invalid')
    if indices is None and args.fraction != 100:
        raise ValueError('Reduced-data runs require explicit TRAIN indices')
    if args.action == 'plan':
        print(json.dumps({'variant':args.variant,'seed':args.seed,'fraction':recipe['fraction'],
                          'train_count':count, 'ridge_sha256':recipe['ridge_sha256'],
                          'indices_sha256':recipe.get('indices_sha256'), 'output':str(root),'stages':{s:{k:v for k,v in item.items() if k!='indices'}
                          for s,item in recipe['stages'].items()},
                          'train_index_order':'manifest' if recipe['stages']['spatial']['indices'] is not None else 'dataset order',
                          'test_split_used':False},indent=2))
        return
    if args.data_root is None:
        parser.error('--data-root is required for execution')
    prior_path = args.ridge_dir/f"{recipe['ridge_sha256']}.npz"
    prior = check_prior(recipe, prior_path)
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
            expected = recipe['stages']['spatial']['config']
            if (state['training_config']['seed'] != args.seed
                    or state['model_config']['model_key'] != expected['model_key']
                    or state['model_config']['hidden'] != expected['hidden']):
                raise ValueError('Spatial checkpoint does not match this variant and seed')
            spec = json.loads((root/'spatial/paper_experiment_spec.json').read_text())
            spec_digest = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            if (spec_digest != state['experiment_spec_hash'] or spec['stage'] != 'spatial'
                    or spec['fraction'] != recipe['fraction'] or spec['variant'] != args.variant
                    or spec.get('indices_sha256') != recipe.get('indices_sha256')):
                raise ValueError('Spatial checkpoint uses a different training subset')
            model = build_model(**state['model_config']).to(device).eval()
            model.load_state_dict(state['model_state'],strict=True)
            for split,loader in loaders.items():
                write_spatial_anchor_cache(root/'cache'/f'{split}.h5',model=model,prior=prior,
                    loader=loader,device=device,split=split,checkpoint_path=spatial_path,
                    prior_path=prior_path,sample_provenance={'test_split_used':False,'seed':args.seed,'fraction':recipe['fraction']},
                    expected_sample_count=count if split=='train' else 1800)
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
        for split, loader in loaders.items():
            expected = list(range(1800))
            if split == 'train':
                expected = indices if indices is not None else list(range(count))
            if list(loader.dataset.source_dataset.indices) != expected:
                raise ValueError(f'{split} cache indices do not match the selected run')
        indices = loaders['train'].dataset.source_dataset.indices.tolist()
    result = train(training_config(recipe,args.action),loaders['train'],loaders['validation'],
                   run_dir=root/args.action,device=device,
                   prior_path=None if args.variant=='ASTRF-D' and args.action=='spatial' else prior_path,
                   spatial_reference=spatial_path if args.action=='temporal' else None,
                   sample_indices=indices,experiment_spec={'variant':args.variant,'seed':args.seed,
                   'stage':args.action,'fraction':recipe['fraction'],'test_split_used':False,
                   'indices_sha256':recipe.get('indices_sha256'), 'ridge_sha256':recipe['ridge_sha256'],
                   'source_config_sha256':stage['source_config_sha256']})
    print(json.dumps(result,indent=2,default=str))


if __name__=='__main__':
    main()
