"""Portable entry point for archived EDSR/LPAN training and Ridge-Linear evaluation."""
import argparse
from importlib.resources import files
import json
from pathlib import Path

import torch

from . import baseline_core as core
from prist_ris.data import make_loader
from prist_ris.prior import RidgePrior
from prist_ris.models import linear_trend_non_pilot
from prist_ris.engine import evaluate


class RidgeLinear(torch.nn.Module):
    output_time_index = (0,1,2,3,4,5)

    def forward(self,batch,prior):
        query = batch['query_time'][0] if batch['query_time'].ndim>1 else batch['query_time']
        predicted = linear_trend_non_pilot(prior,query,(0,3))
        return torch.stack([prior[:,0],predicted[:,0],predicted[:,1],prior[:,1],predicted[:,2],predicted[:,3]],dim=1)


def read_config(method,fraction,seed):
    path = files('astrf').joinpath(f'configs/baselines/{method}_f{fraction:03d}_s{seed}.json')
    if not path.is_file():
        raise ValueError('No archived recipe for this case; supplementary experiments need separate configs')
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','train','evaluate'])
    parser.add_argument('--method',choices=['edsr','lpan','ridge-linear'],required=True)
    parser.add_argument('--fraction',type=int,choices=[10,25,50,100],default=100)
    parser.add_argument('--seed',type=int,choices=[123,456,789],default=123)
    parser.add_argument('--data-root',type=Path)
    parser.add_argument('--output-root',type=Path,default=Path('runs/baselines'))
    parser.add_argument('--repository-root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--checkpoint-sha256')
    parser.add_argument('--prior',type=Path)
    parser.add_argument('--prior-sha256')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--workers',type=int,default=0)
    args = parser.parse_args()
    if args.method=='ridge-linear':
        if args.action!='evaluate':
            parser.error('Ridge-Linear uses a fitted TRAIN prior; select evaluate')
        if args.prior is None or args.prior_sha256 is None:
            parser.error('Ridge evaluation requires --prior and --prior-sha256')
        if core.sha256(args.prior)!=args.prior_sha256:
            raise ValueError('Ridge hash mismatch')
        prior = RidgePrior.load(args.prior)
        if prior.fit_split!='train' or prior.target_blocks!=(0,3):
            raise ValueError('Expected TRAIN-fitted q0/q3 Ridge')
    else:
        config = read_config(args.method,args.fraction,args.seed)
        if args.action=='plan':
            print(json.dumps(config,indent=2)); return
    if args.data_root is None:
        parser.error('--data-root is required for execution')
    device = torch.device(args.device)
    if args.action=='train':
        if config['amp'] and device.type!='cuda':
            parser.error('This formal EDSR recipe requires CUDA AMP')
        manifest = args.repository_root/'experiments/subsets'/f'data_efficiency_seed{args.seed}.json'
        indices = core.get_indices(manifest,args.seed,args.fraction/100)
        digest = core.hashlib.sha256(core.np.asarray(indices,dtype='<i8').tobytes()).hexdigest()
        if digest!=config['indices_sha256']:
            raise ValueError('Subset order differs from the formal baseline run')
        if args.method=='lpan':
            for filename, key in [('models.py','lpan_model_sha256'),('objectives.py','lpan_objective_sha256')]:
                if core.sha256(args.repository_root/'lpan'/filename)!=config[key]:
                    raise ValueError('Pinned LPAN source differs from formal configuration')
        case = core.Case(args.method,args.fraction/100,args.seed,str(manifest),core.sha256(manifest),digest,len(indices))
        if (args.output_root/'runs'/case.name).exists():
            raise FileExistsError('Use a fresh output root; this launcher does not resume or overwrite')
        options = argparse.Namespace(**{k:config[k] for k in ['epochs','batch_size','lr','final_lr',
            'weight_decay','grad_clip','amp','early_stopping','min_epochs','patience','validation_batch_size']},
            workers=args.workers,output_root=args.output_root,data_root=args.data_root,
            source_root=args.repository_root,lpan_repo=args.repository_root,lpan_commit=config['lpan_repo_commit'])
        core.run_case(options,case,device); return
    loader = make_loader(args.data_root,'mobility','test',batch_size=32,workers=args.workers,
                         seed=args.seed,shuffle=False,allow_test=True)
    with torch.inference_mode():
        if args.method=='ridge-linear':
            result = evaluate(RidgeLinear().to(device),loader,device,prior=prior,target_blocks=None)
        else:
            if args.checkpoint is None or args.checkpoint_sha256 is None:
                parser.error('Evaluation requires --checkpoint and --checkpoint-sha256')
            if core.sha256(args.checkpoint)!=args.checkpoint_sha256:
                raise ValueError('Checkpoint hash mismatch')
            model = (core.EDSRBaselineRIS() if args.method=='edsr' else core.load_existing_lpan(args.repository_root)).to(device)
            state = torch.load(args.checkpoint,map_location='cpu',weights_only=True)
            model.load_state_dict(state['model'],strict=True)
            result = core.evaluate(model,args.method,loader,device)
    print(json.dumps({'method':args.method,'split':'test','result':result},indent=2))


if __name__=='__main__':
    main()
