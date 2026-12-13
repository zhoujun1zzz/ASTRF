import hashlib

import pytest
import torch

from astrf.checkpoints import load_inference_model
from astrf.model import ASTRF
from astrf.core.engine import evaluate
from astrf.core.models import canonical_batch


def test_checkpoint_digest_and_strict_state(tmp_path):
    path = tmp_path/'compact.pth'
    state = dict(schema='astrf.inference.v1',variant='ASTRF-L',seed=123,
                 model_state=ASTRF('ASTRF-L').state_dict())
    state['model_state'].pop(next(iter(state['model_state'])))
    torch.save(state,path)
    with pytest.raises(ValueError,match='SHA256'):
        load_inference_model(path,expected_sha256='0'*64)
    with pytest.raises(RuntimeError,match='Missing key'):
        load_inference_model(path,expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def test_compact_model_works_with_historical_evaluator():
    model = ASTRF('ASTRF-D').eval()
    batch = canonical_batch('mobility')
    batch['obs_h'] = torch.randn_like(batch['obs_h'])
    with torch.inference_mode():
        batch['target_h'] = model(batch)
        result = evaluate(model,[batch],torch.device('cpu'),prior=None,target_blocks=None)
    assert result['nmse_linear'] == 0
