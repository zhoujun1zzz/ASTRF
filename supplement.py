"""Run the training-fraction supplement from an ASTRF source checkout."""
import argparse, json, hashlib, os, sys, time, shutil, statistics
from pathlib import Path
import torch, numpy as np
from astrf.presets import read_preset
from astrf import baseline_core as base
from astrf.baselines import RidgeLinear, read_config
from astrf.training import read_recipe, training_config
from astrf.core.data import make_loader, resolve_dataset_source, validate_dataset_source
from astrf.core.engine import train, evaluate, require_checkpoint_contract
from astrf.core.models import build_model
from astrf.core.anchor_cache import write_spatial_anchor_cache, make_anchor_cache_loader
from astrf.core.prior import RidgePrior
from astrf.core.checkpoint import load_checkpoint

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('ASTRF_ROOT', HERE / 'outputs')).expanduser().resolve()
DATA=ROOT/'data'
RUN=ROOT/'runs/supp_v1'
OUT=ROOT/'results/supp_v1'
seeds=(123,456,789)
fractions=(10,25,50)
def prepare():
    priors={}
    for p in (HERE / 'assets/ridge').glob('*.npz'):
        m=RidgePrior.load(p).metadata()
        if base.sha256(p)!=p.stem or m['fit_split']!='train' or m['test_split_used'] or m['target_blocks']!=[0,3]:
            raise ValueError(p)
        key=(round(100*m['fraction']),m['seed'])
        if key in priors: raise ValueError(key)
        priors[key]=(p,m)
    cases={}
    for s in seeds:
        path=HERE / Path(f'assets/subsets/data_efficiency_seed{s}.json')
        previous=[]
        for f in (*fractions,100):
            ids=base.get_indices(path,s,f/100)
            p,m=priors[f,s]
            digest=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
            ix=hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()
            if digest!=m['indices_hash'] or m['sample_count']!=len(ids) or ids[:len(previous)]!=previous:
                raise ValueError(f'Ridge/subset mismatch {s} {f}')
            if f<100 and ix!=read_config('lpan',f,s)['indices_sha256']: raise ValueError('baseline subset mismatch')
            cases[f,s]=(ids,p,base.Case('edsr',f/100,s,str(path),base.sha256(path),ix,len(ids)))
            previous=ids
    print('SUBSETS_OK 12 matched Ridge priors, nested indices',flush=True)
    return cases

def verify(splits,data=DATA):
    hashes=json.loads((HERE / 'astrf/configs/manifests/supplement_data.json').read_text())
    for split in splits:
        source=resolve_dataset_source(data,'mobility',split)
        size,digest=hashes[source.path.name]
        if source.path.stat().st_size!=size: raise ValueError(f'{split} incomplete, expected {size} bytes')
        if base.sha256(source.path)!=digest: raise ValueError(f'{split} SHA256 mismatch')
        print('DATA_OK',split,validate_dataset_source(source)['samples'],flush=True)

def stage(f,s,case,device,workers):
    ids,p,c=case
    recipe=read_recipe('ASTRF-L',s)
    root=RUN/f'lite_f{f:03d}_s{s}'
    spatial=root/'spatial/checkpoints/best_checkpoint.pth'
    prior=RidgePrior.load(p)
    for name in ('spatial','temporal'):
        dest=root/name
        if (dest/'results/final_result.json').is_file() and (dest/'checkpoints/best_checkpoint.pth').is_file(): continue
        conf=training_config(recipe,name)
        loaders={}
        if name=='temporal':
            state=load_checkpoint(spatial,torch.device('cpu'))
            require_checkpoint_contract(state,'cache',expected_domain='mobility')
            model=build_model(**state['model_config']).to(device).eval()
            model.load_state_dict(state['model_state'],strict=True)
        for split in ('train','validation'):
            training=split=='train'
            size=recipe['stages'][name]['batch_size' if training else 'validation_batch_size']
            kw=dict(batch_size=size,workers=workers,seed=s,shuffle=training)
            if name=='spatial':
                loader=make_loader(DATA,'mobility',split,indices=ids if training else None,**kw)
            else:
                cache=root/'cache'/f'{split}.h5'
                if not cache.exists():
                    raw=make_loader(DATA,'mobility',split,indices=ids if training else None,batch_size=32,workers=workers,seed=s,shuffle=False)
                    temp=cache.with_suffix('.partial')
                    if temp.exists(): temp.rename(temp.with_suffix(f'.incomplete-{time.time_ns()}'))
                    write_spatial_anchor_cache(temp,model=model,prior=prior,loader=raw,device=device,split=split,
                        checkpoint_path=spatial,prior_path=p,sample_provenance={'test_split_used':False,'fraction':f/100,'seed':s},
                        expected_sample_count=len(ids) if training else 1800)
                    temp.replace(cache)
                loader=make_anchor_cache_loader(cache,resolve_dataset_source(DATA,'mobility',split),expected_checkpoint=spatial,expected_prior=p,**kw)
                if list(loader.dataset.source_dataset.indices)!=(ids if training else list(range(1800))): raise ValueError('cache index mismatch')
            loaders[split]=loader
        last=dest/'checkpoints/last_checkpoint.pth'
        if dest.exists() and not last.exists(): dest.rename(dest.with_name(name+f'.incomplete-{time.time_ns()}'))
        print('STAGE',root.name,name,flush=True)
        train(conf,loaders['train'],loaders['validation'],run_dir=dest,device=device,prior_path=p,
              resume=last if last.exists() else None,spatial_reference=spatial if name=='temporal' else None,
              sample_indices=ids,experiment_spec={'variant':'ASTRF-L','fraction':f/100,'seed':s,'stage':name,
              'indices_sha256':c.indices_sha256,'ridge_sha256':p.stem,'test_split_used':False})
    return root/'temporal/checkpoints/best_checkpoint.pth'

def edsr(s,case,device,workers):
    ids,p,c=case
    cfg=read_config('edsr',100,s)
    options=argparse.Namespace(**{k:cfg[k] for k in ['epochs','batch_size','lr','final_lr','weight_decay','grad_clip','amp','early_stopping','min_epochs','patience','validation_batch_size']},
        workers=workers,output_root=RUN,data_root=DATA,source_root=HERE,lpan_repo=HERE,lpan_commit=None)
    base.run_case(options,c,device)

def load_bundle_model(directory, key, device):
    manifest = json.loads((HERE / 'astrf/configs/manifests/supplement_weights.json').read_text())
    entry = manifest[key]
    path = directory / (key + '.pth')
    if base.sha256(path) != entry['sha256']:
        raise ValueError(f'Incorrect inference file for {key}')
    model = (base.EDSRBaselineRIS() if key.startswith('edsr_') else
             build_model(**read_preset('ASTRF-L')['temporal_model']))
    model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'), strict=True)
    return model.to(device).eval()


def test_case(method,f,s,case,device,workers,weights=None):
    ids,p,c=case
    key=f'{method}_f{f:03d}_s{s}'
    file=OUT/f'{key}.json'
    checkpoint=None
    if method=='edsr': checkpoint=RUN/'runs'/c.name/'best_checkpoint.pth'
    if method=='lite': checkpoint=RUN/f'lite_f{f:03d}_s{s}/temporal/checkpoints/best_checkpoint.pth'
    if weights and checkpoint:
        checkpoint = weights / (key + '.pth')
    digest=base.sha256(checkpoint) if checkpoint else p.stem
    if file.exists():
        saved=json.loads(file.read_text())
        if (saved['sha256']!=digest or saved['indices_sha256']!=c.indices_sha256
                or saved['split']!='test' or saved['metrics']['overall']['sample_count']!=9000):
            raise ValueError('Incompatible cached results. Use a fresh ASTRF_ROOT.')
        return saved['nmse_db']
    loader=make_loader(DATA,'mobility','test',batch_size=32,workers=workers,seed=s,shuffle=False,allow_test=True)
    with torch.inference_mode():
        if weights and checkpoint:
            model=load_bundle_model(weights,key,device)
            if method=='edsr':
                metrics=base.evaluate(model,'edsr',loader,device)
            else:
                metrics=evaluate(model,loader,device,prior=RidgePrior.load(p),target_blocks=None)['diagnostics']
        elif method=='edsr':
            model=base.EDSRBaselineRIS().to(device)
            model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['model'])
            metrics=base.evaluate(model,'edsr',loader,device)
        else:
            if method=='lite':
                state=load_checkpoint(checkpoint,torch.device('cpu'))
                require_checkpoint_contract(state,'TEST',expected_domain='mobility')
                if state['prior_metadata']['sha256']!=p.stem: raise ValueError('wrong prior')
                model=build_model(**state['model_config'])
                model.load_state_dict(state['model_state'])
            else: model=RidgeLinear()
            metrics=evaluate(model.to(device),loader,device,prior=RidgePrior.load(p),target_blocks=None)['diagnostics']
    overall=metrics['overall']
    if overall['sample_count']!=9000 or not np.isfinite(overall['nmse_db']): raise ValueError('invalid test metrics')
    base.write_json(file,dict(method=method,fraction=f/100,seed=s,sha256=digest,indices_sha256=c.indices_sha256,
                    split='test',nmse_db=overall['nmse_db'],metrics=metrics))
    print('TEST_OK',file.name,overall['nmse_db'],flush=True)
    return overall['nmse_db']

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['check','train','test','ridge','all'])
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--weights-dir',type=Path,help='Extracted supplement inference bundle for test only')
    a=parser.parse_args()
    if a.weights_dir and a.action!='test':
        parser.error('--weights-dir requires test')
    cases=prepare()
    if a.action=='check': return
    if sys.platform != "linux":
        parser.error("Training and evaluation require Linux with CUDA")
    import fcntl
    RUN.mkdir(exist_ok=True,parents=True)
    lock=(RUN/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    device=torch.device('cuda:0')
    print('GPU',torch.cuda.get_device_name(),torch.__version__,torch.version.cuda,'free GiB',shutil.disk_usage(ROOT).free/2**30,flush=True)
    if a.action in ('train','all'):
        verify(['train','validation'])
        for f in fractions:
            for s in seeds:
                print('TRAIN',f,s,flush=True)
                edsr(s,cases[f,s],device,a.workers)
                stage(f,s,cases[f,s],device,a.workers)
        print('TRAIN_COMPLETE',flush=True)
    if a.action in ('test','ridge','all'):
        verify(['test'])
        summary={}
        for method in (['ridge'] if a.action=='ridge' else ['ridge','edsr','lite']):
            for f in ((*fractions,100) if method=='ridge' else fractions):
                vals=[test_case(method,f,s,cases[f,s],device,a.workers,a.weights_dir) for s in seeds]
                summary[f'{method}_{f}']=dict(seed_order=seeds,db=vals,mean_db=statistics.mean(vals),sample_sd_db=statistics.stdev(vals))
                base.write_json(OUT/('ridge_summary.json' if a.action=='ridge' else 'summary.json'),summary)
        print('TEST_COMPLETE',flush=True)
if __name__=='__main__': main()
