import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from astrf.training import read_recipe, training_config
from astrf.baselines import read_config, RidgeLinear
from astrf.baseline_core import get_indices, lpan_batch, model_output, training_loss
from prist_ris.models import canonical_batch, build_model
from prist_ris.engine import configure_adaptation

ROOT=Path(__file__).resolve().parents[1]


def test_all_nine_training_recipes_and_order():
    for variant in ['ASTRF-D','ASTRF-P','ASTRF-L']:
        for seed in [123,456,789]:
            recipe=read_recipe(variant,seed)
            spatial=training_config(recipe,'spatial')
            temporal=training_config(recipe,'temporal')
            assert spatial.seed==temporal.seed==seed
            assert spatial.epochs==100 and temporal.epochs==30
            assert temporal.adaptation=='temporal_only'
            assert recipe['stages']['spatial']['batch_size']==32
            assert recipe['stages']['temporal']['batch_size']==16
            indices=recipe['stages']['spatial']['indices']
            assert indices is None or (len(indices)==20000 and set(indices)==set(range(20000)))
    # This actual run used seed123's full-data manifest, despite model seed456.
    assert read_recipe('ASTRF-L',456)['stages']['spatial']['indices']==read_recipe('ASTRF-L',123)['stages']['spatial']['indices']


def test_all_baseline_subset_orders_match_recorded_hashes():
    for method,fractions in [('edsr',[100]),('lpan',[10,25,50])]:
        for fraction in fractions:
            for seed in [123,456,789]:
                config=read_config(method,fraction,seed)
                indices=get_indices(ROOT/'experiments/subsets'/f'data_efficiency_seed{seed}.json',seed,fraction/100)
                assert hashlib.sha256(np.asarray(indices,dtype='<i8').tobytes()).hexdigest()==config['indices_sha256']
    with pytest.raises(ValueError,match='No archived recipe'):
        read_config('edsr',25,123)


def test_ridge_linear_extrapolates_instead_of_clamping():
    batch=canonical_batch('mobility')
    anchors=torch.stack([torch.zeros(1,256,64,2),torch.full((1,256,64,2),3.)],dim=1)
    output=RidgeLinear()(batch,anchors)
    for q in range(6):
        torch.testing.assert_close(output[:,q],torch.full_like(output[:,q],float(q)))


def test_lpan_actual_progressive_loss_backward():
    from lpan.models import build_model as lpan_model
    model=lpan_model('lpan_progressive',domain='mobility')
    batch=canonical_batch('mobility')
    batch['obs_h']=torch.randn_like(batch['obs_h'])
    batch['target_h']=torch.randn_like(batch['target_h'])
    batch=lpan_batch(batch,torch.device('cpu'))
    output=model_output(model,'lpan',torch.empty(0),batch)
    loss=training_loss('lpan',output,torch.empty(0),batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())


def test_temporal_stage_uses_cached_anchors_and_freezes_spatial():
    from astrf.presets import read_preset
    model=build_model(**read_preset('ASTRF-L')['temporal_model'])
    configure_adaptation(model,'temporal_only')
    assert all(not p.requires_grad for p in model.backbone.parameters())
    batch=canonical_batch('mobility')
    batch['spatial_anchors']=torch.randn(1,2,256,64,2)
    batch['obs_h'].fill_(float('nan'))
    output=model(batch,None)
    loss=output.square().mean();loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None for p in model.backbone.parameters())
