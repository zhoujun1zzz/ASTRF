"""Verify released weights, run a synthetic check, or evaluate a local dataset."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from .checkpoints import load_inference_model
from .presets import VARIANTS
from .core.data import make_loader
from .core.engine import evaluate
from .core.models import canonical_batch
from .core.prior import RidgePrior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['smoke','evaluate'])
    parser.add_argument('--weights-dir', type=Path, required=True)
    parser.add_argument('--variant', choices=VARIANTS, required=True)
    parser.add_argument('--seed', type=int, choices=[123,456,789], default=123)
    parser.add_argument('--ridge-dir', type=Path, default=Path('assets/ridge'))
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--split', choices=['validation','test'], default='test')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if args.action == 'evaluate' and args.data_root is None:
        parser.error('evaluate requires --data-root')
    torch.set_num_threads(args.threads)
    manifest_path = args.weights_dir / 'manifest.json'
    if not manifest_path.is_file():
        parser.error('Missing manifest.json. For the v1.1.0 supplement use supplement.py test.')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if 'weights' not in manifest:
        parser.error('Expected a full-data or local export manifest. For v1.1.0 use supplement.py test.')
    rows = [r for r in manifest['weights'] if r['variant']==args.variant and r['seed']==args.seed]
    if len(rows) != 1:
        raise ValueError('Expected one manifest entry for the selected variant and seed')
    row = rows[0]
    filename = row['file']
    if Path(filename).name != filename:
        raise ValueError('Weight filename must be a basename')
    model, meta = load_inference_model(args.weights_dir/filename,
                                      expected_sha256=row['sha256'], device=args.device)
    if meta['variant'] != args.variant or meta['seed'] != args.seed:
        raise ValueError('Manifest and checkpoint identity mismatch')
    prior = None
    if model.uses_prior:
        digest = meta['ridge_sha256']
        path = args.ridge_dir/f'{digest}.npz'
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('Ridge SHA256 mismatch')
        prior = RidgePrior.load(path)
        if prior.fit_split != 'train' or prior.target_blocks != (0,3):
            raise ValueError('Expected TRAIN-fitted q0/q3 Ridge prior')
    device = torch.device(args.device)
    with torch.inference_mode():
        if args.action == 'smoke':
            torch.manual_seed(args.seed)
            batch = canonical_batch('mobility',device=device)
            batch['obs_h'] = torch.randn_like(batch['obs_h'])
            result = model(batch,prior.predict(batch) if prior else None)
            if not torch.isfinite(result).all():
                raise ValueError('Nonfinite model output')
            output = {'synthetic_only':True,'output_shape':list(result.shape)}
        else:
            loader = make_loader(args.data_root,'mobility',args.split,
                                 batch_size=args.batch_size,workers=args.workers,
                                 seed=args.seed,shuffle=False,allow_test=args.split=='test')
            output = evaluate(model,loader,device,prior=prior,target_blocks=None)
            output.update(synthetic_only=False,split=args.split)
    if 'fraction' in meta:
        output['training_fraction'] = meta['fraction']
    print(json.dumps(dict(variant=args.variant,seed=args.seed,trained_weights_loaded=True,
                          checkpoint_sha256=row['sha256'],**output),indent=2))


if __name__ == '__main__':
    main()
