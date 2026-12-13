"""Export a locally trained two-stage run into the compact inference format."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from .model import ASTRF
from .presets import VARIANTS
from .core.engine import require_checkpoint_contract
from .core.models import build_model, canonical_batch


def read_training_state(path):
    module=importlib.import_module('numpy._core.multiarray' if int(np.__version__.split('.')[0])>=2 else 'numpy.core.multiarray')
    with torch.serialization.safe_globals([module._reconstruct,np.ndarray,
                                           np.dtype,type(np.dtype('uint32'))]):
        state=torch.load(path,map_location='cpu',weights_only=True)
    require_checkpoint_contract(state,'inference export',expected_domain='mobility')
    model=build_model(**state['model_config']).eval()
    model.load_state_dict(state['model_state'],strict=True)
    return state,model


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--variant',choices=VARIANTS,required=True)
    parser.add_argument('--seed',type=int,choices=[123,456,789],required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    temporal_path=args.run_root/'temporal/checkpoints/best_checkpoint.pth'
    spatial_path=args.run_root/'spatial/checkpoints/best_checkpoint.pth'
    temporal,original=read_training_state(temporal_path)
    spatial,anchor_model=read_training_state(spatial_path)
    for state in [spatial,temporal]:
        if state['training_config']['seed']!=args.seed:
            raise ValueError('Requested seed differs from trained checkpoint')
    specs = []
    for stage, state in [('spatial', spatial), ('temporal', temporal)]:
        path = args.run_root / stage / 'paper_experiment_spec.json'
        if path.exists():
            spec = json.loads(path.read_text(encoding='utf-8'))
            encoded = json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()
            if hashlib.sha256(encoded).hexdigest() != state['experiment_spec_hash']:
                raise ValueError('Run metadata does not match checkpoint')
            if spec['variant'] != args.variant or spec['seed'] != args.seed or spec['stage'] != stage:
                raise ValueError('Run metadata does not match export request')
            specs.append((spec['fraction'], spec.get('indices_sha256')))
    if specs and (len(specs) != 2 or specs[0] != specs[1]):
        raise ValueError('Spatial and temporal stages must share the same training subset')
    model=ASTRF(args.variant).eval()
    if spatial['model_config']['model_key']!=model.spatial.config.model_key:
        raise ValueError('Requested route differs from spatial checkpoint')
    model.spatial.load_state_dict({k:spatial['model_state'][k] for k in model.spatial.state_dict()},strict=True)
    model.temporal.load_state_dict({k:temporal['model_state'][k] for k in model.temporal.state_dict()},strict=True)
    batch=canonical_batch('mobility')
    batch['obs_h']=torch.randn_like(batch['obs_h'])
    prior=torch.randn(1,2,256,64,2) if model.uses_prior else None
    with torch.inference_mode():
        ref_batch={**batch,'spatial_anchors':anchor_model(batch,prior)}
        torch.testing.assert_close(model(batch,prior),original(ref_batch,prior),rtol=0,atol=0)
    sources={label:hashlib.sha256(path.read_bytes()).hexdigest() for label,path in [('spatial',spatial_path),('temporal',temporal_path)]}
    ridge=temporal['prior_metadata']['sha256'] if model.uses_prior else None
    payload=dict(schema='astrf.inference.v1',variant=args.variant,seed=args.seed,source_sha256=sources,
                 ridge_sha256=ridge,model_state=model.state_dict())
    if specs:
        payload['fraction'], payload['indices_sha256'] = specs[0]
    # Exclusive directory creation prevents overwriting an existing release bundle.
    args.output.mkdir(parents=True,exist_ok=False)
    filename=f'{args.variant}_seed{args.seed}.pth'
    torch.save(payload,args.output/filename)
    row={k:v for k,v in payload.items() if k not in ['schema','model_state']}
    row.update(file=filename,sha256=hashlib.sha256((args.output/filename).read_bytes()).hexdigest(),
               origin='local training')
    (args.output/'manifest.json').write_text(json.dumps({'schema':'astrf.inference_manifest.v1','weights':[row]},indent=2),encoding='utf-8')
    print(json.dumps(row,indent=2))


if __name__=='__main__':
    main()
